from __future__ import annotations

import base64
import ctypes
import hashlib
import hmac
import json
import os
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Literal, Optional

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, ed25519, x25519
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

try:
    import oqs  # type: ignore
    _HAS_LIBOQS = True
except Exception:
    oqs = None
    _HAS_LIBOQS = False

INFO_ENC = b"KavachAI-v1-PayloadEnc"
INFO_AUTH = b"KavachAI-v1-SessionAuth"
REPLAY_WINDOW_SECONDS = int(os.getenv("KAVACH_REPLAY_WINDOW_SECONDS", "60"))
ALLOW_DEV_FALLBACK = os.getenv("KAVACH_ALLOW_DEV_FALLBACK", "true").lower() in {"1", "true", "yes"}


def secure_zeroize(buf: Optional[bytearray | memoryview]) -> None:
    if buf is None:
        return
    if isinstance(buf, memoryview):
        if buf.readonly or buf.nbytes == 0:
            return
        raw = (ctypes.c_char * buf.nbytes).from_buffer(buf)
        ctypes.memset(ctypes.addressof(raw), 0, buf.nbytes)
        del raw
        return
    if isinstance(buf, bytearray):
        length = len(buf)
        if length == 0:
            return
        raw = (ctypes.c_char * length).from_buffer(buf)
        ctypes.memset(ctypes.addressof(raw), 0, length)
        del raw
        buf.clear()


@dataclass
class EphemeralKEMState:
    session_id: str
    x25519_private: x25519.X25519PrivateKey
    x25519_public_bytes: bytes
    p256_private: ec.EllipticCurvePrivateKey
    p256_public_spki_bytes: bytes
    mlkem_public_bytes: bytes
    mlkem_secret_buf: bytearray
    pqc_mode: str
    _oqs_kem: Any = None

    def wipe(self) -> None:
        secure_zeroize(self.mlkem_secret_buf)
        if self._oqs_kem is not None:
            try:
                self._oqs_kem.free()
            except Exception:
                pass
            self._oqs_kem = None


def create_ephemeral_kem_state(session_id: str) -> EphemeralKEMState:
    x_priv = x25519.X25519PrivateKey.generate()
    x_pub = x_priv.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    p256_priv = ec.generate_private_key(ec.SECP256R1())
    p256_pub_spki = p256_priv.public_key().public_bytes(
        encoding=serialization.Encoding.DER,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )

    if _HAS_LIBOQS:
        kem = oqs.KeyEncapsulation("ML-KEM-768")
        mlkem_pub = kem.generate_keypair()
        return EphemeralKEMState(
            session_id=session_id,
            x25519_private=x_priv,
            x25519_public_bytes=x_pub,
            p256_private=p256_priv,
            p256_public_spki_bytes=p256_pub_spki,
            mlkem_public_bytes=mlkem_pub,
            mlkem_secret_buf=bytearray(kem.export_secret_key()),
            pqc_mode="X25519+ML-KEM-768",
            _oqs_kem=kem,
        )

    if not ALLOW_DEV_FALLBACK:
        raise RuntimeError("liboqs-python required when KAVACH_ALLOW_DEV_FALLBACK=false")

    dev_seed = hashlib.sha256(f"kavach-dev-mlkem-{session_id}".encode()).digest()
    return EphemeralKEMState(
        session_id=session_id,
        x25519_private=x_priv,
        x25519_public_bytes=x_pub,
        p256_private=p256_priv,
        p256_public_spki_bytes=p256_pub_spki,
        mlkem_public_bytes=hashlib.shake_256(dev_seed + b"pk").digest(1184),
        mlkem_secret_buf=bytearray(dev_seed),
        pqc_mode="X25519+DEV-SIM-MLKEM768",
    )


def derive_session_keys(ikm_bytes: bytes, session_id: str) -> tuple[bytearray, bytearray]:
    ikm = bytearray(ikm_bytes)
    salt = hashlib.sha256(session_id.encode("utf-8")).digest()
    try:
        k_enc = bytearray(
            HKDF(algorithm=hashes.SHA256(), length=32, salt=salt, info=INFO_ENC).derive(bytes(ikm))
        )
        k_auth = bytearray(
            HKDF(algorithm=hashes.SHA256(), length=32, salt=salt, info=INFO_AUTH).derive(bytes(ikm))
        )
        return k_enc, k_auth
    finally:
        secure_zeroize(ikm)


def verify_replay_window(timestamp_utc: str, max_skew: int = REPLAY_WINDOW_SECONDS) -> None:
    parsed = datetime.fromisoformat(timestamp_utc.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("Timezone offset required in timestamp_utc")
    delta = abs((datetime.now(timezone.utc) - parsed.astimezone(timezone.utc)).total_seconds())
    if delta > max_skew:
        raise ValueError(f"Request timestamp outside ±{max_skew}s window")


def build_aad(session_id: str, timestamp_utc: str) -> bytes:
    return f"kavachai:v1|{session_id}|{timestamp_utc}".encode("utf-8")


def decapsulate_and_decrypt(
    kem_state: EphemeralKEMState,
    eph_pk_x25519_b64: Optional[str],
    eph_pk_p256_spki_b64: Optional[str],
    ct_mlkem768_b64: Optional[str],
    nonce_b64: str,
    ciphertext_b64: str,
    timestamp_utc: str,
) -> tuple[dict[str, Any], str]:
    verify_replay_window(timestamp_utc)

    if eph_pk_p256_spki_b64:
        # Native browser WebCrypto ECDH P-256 + HKDF-SHA256 + AES-256-GCM
        client_pub = serialization.load_der_public_key(base64.b64decode(eph_pk_p256_spki_b64))
        if not isinstance(client_pub, ec.EllipticCurvePublicKey):
            raise ValueError("Invalid P-256 public key")
        shared_secret = kem_state.p256_private.exchange(ec.ECDH(), client_pub)
        ikm_bytes = shared_secret
    elif eph_pk_x25519_b64 and ct_mlkem768_b64:
        # Hybrid X25519 + ML-KEM-768
        client_pub_bytes = base64.b64decode(eph_pk_x25519_b64)
        if len(client_pub_bytes) != 32:
            raise ValueError("eph_pk_x25519_b64 must decode to 32 bytes")
        shared_x = kem_state.x25519_private.exchange(
            x25519.X25519PublicKey.from_public_bytes(client_pub_bytes)
        )
        ct_mlkem = base64.b64decode(ct_mlkem768_b64)
        shared_pq = (
            kem_state._oqs_kem.decap_secret(ct_mlkem)
            if kem_state._oqs_kem is not None
            else hashlib.sha256(ct_mlkem).digest()
        )
        ikm_bytes = shared_x + shared_pq
    else:
        raise ValueError("Missing ephemeral client public key")

    k_enc, k_auth = derive_session_keys(ikm_bytes, kem_state.session_id)
    try:
        aad = build_aad(kem_state.session_id, timestamp_utc)
        plaintext_buf = bytearray(
            AESGCM(bytes(k_enc)).decrypt(
                base64.b64decode(nonce_b64),
                base64.b64decode(ciphertext_b64),
                aad,
            )
        )
        try:
            payload = json.loads(plaintext_buf.decode("utf-8"))
        finally:
            secure_zeroize(plaintext_buf)
        bearer = base64.urlsafe_b64encode(bytes(k_auth)).decode("ascii").rstrip("=")
        return payload, bearer
    finally:
        secure_zeroize(k_enc)
        secure_zeroize(k_auth)


def constant_time_match(expected: str, provided: str) -> bool:
    return hmac.compare_digest(expected.encode("utf-8"), provided.encode("utf-8"))


class MLDSASignerService:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._oqs_signer: Any = None
        self._ed_private: ed25519.Ed25519PrivateKey | None = None
        self._sk_buf = bytearray()

        if _HAS_LIBOQS:
            self.algorithm: Literal["ML-DSA-65", "Ed25519-DEV-FALLBACK"] = "ML-DSA-65"
            self._oqs_signer = oqs.Signature("ML-DSA-65")
            self._pk_bytes = self._oqs_signer.generate_keypair()
            self._sk_buf = bytearray(self._oqs_signer.export_secret_key())
        else:
            self.algorithm = "Ed25519-DEV-FALLBACK"
            self._ed_private = ed25519.Ed25519PrivateKey.generate()
            self._pk_bytes = self._ed_private.public_key().public_bytes(
                encoding=serialization.Encoding.Raw,
                format=serialization.PublicFormat.Raw,
            )

    @property
    def public_key_b64(self) -> str:
        return base64.b64encode(self._pk_bytes).decode("ascii")

    @staticmethod
    def canonicalize(payload: dict[str, Any]) -> bytes:
        return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")

    def sign_canonical(self, payload: dict[str, Any]) -> tuple[str, str]:
        canonical = self.canonicalize(payload)
        digest = hashlib.sha256(canonical).hexdigest()
        with self._lock:
            if self._oqs_signer is not None:
                sig = self._oqs_signer.sign(canonical)
            elif self._ed_private is not None:
                sig = self._ed_private.sign(canonical)
            else:
                raise RuntimeError("Signer shut down")
        return digest, base64.b64encode(sig).decode("ascii")

    def shutdown(self) -> None:
        with self._lock:
            secure_zeroize(self._sk_buf)
            if self._oqs_signer is not None:
                try:
                    self._oqs_signer.free()
                except Exception:
                    pass
                self._oqs_signer = None
            self._ed_private = None
