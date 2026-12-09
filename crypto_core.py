from __future__ import annotations

import base64
import ctypes
import hashlib
import hmac
import json
import os
import secrets
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Optional

from cryptography.hazmat.primitives.asymmetric import ec, ed25519
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.hashes import SHA256
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives.serialization import (
    Encoding,
    PublicFormat,
    load_der_public_key,
)

try:
    from kyber_py.ml_kem import ML_KEM_768  # type: ignore

    HAS_MLKEM = True
except Exception:
    ML_KEM_768 = None
    HAS_MLKEM = False

try:
    from dilithium_py.ml_dsa import ML_DSA_65  # type: ignore

    HAS_MLDSA = True
except Exception:
    ML_DSA_65 = None
    HAS_MLDSA = False

# Fail-closed PQC policy: never allow silent quantum downgrade in production
ALLOW_CLASSICAL_FALLBACK = os.getenv("KAVACH_ALLOW_CLASSICAL_FALLBACK", "false").lower() == "true"


def secure_zeroize(buf: Optional[bytearray]) -> None:
    if buf is None or len(buf) == 0:
        return
    try:
        raw = (ctypes.c_char * len(buf)).from_buffer(buf)
        ctypes.memset(raw, 0, len(buf))
        del raw
    except Exception:
        for i in range(len(buf)):
            buf[i] = 0
    buf.clear()


def constant_time_match(a: str, b: str) -> bool:
    return hmac.compare_digest(a.encode("utf-8"), b.encode("utf-8"))


@dataclass
class EphemeralKEMState:
    session_id: str
    p256_private_key: ec.EllipticCurvePrivateKey
    p256_public_spki_bytes: bytes
    mlkem_public_bytes: bytes
    mlkem_secret_buf: Optional[bytearray]
    pqc_mode: str
    liveness_challenge: list[str]

    def wipe(self) -> None:
        secure_zeroize(self.mlkem_secret_buf)
        self.mlkem_secret_buf = None


def create_ephemeral_kem_state(session_id: str) -> EphemeralKEMState:
    p256_priv = ec.generate_private_key(ec.SECP256R1())
    p256_spki = p256_priv.public_key().public_bytes(
        encoding=Encoding.DER,
        format=PublicFormat.SubjectPublicKeyInfo,
    )

    if HAS_MLKEM and ML_KEM_768 is not None:
        ek, dk = ML_KEM_768.keygen()
        mlkem_pub = bytes(ek)
        mlkem_sec = bytearray(dk)
        pqc_mode = "HYBRID_P256_MLKEM768_FIPS203"
    else:
        mlkem_pub = b""
        mlkem_sec = None
        pqc_mode = "ECDH_P256_DEV_ONLY"

    turn_dir = secrets.choice(["TURN_LEFT", "TURN_RIGHT"])
    return EphemeralKEMState(
        session_id=session_id,
        p256_private_key=p256_priv,
        p256_public_spki_bytes=p256_spki,
        mlkem_public_bytes=mlkem_pub,
        mlkem_secret_buf=mlkem_sec,
        pqc_mode=pqc_mode,
        liveness_challenge=["BLINK", turn_dir],
    )


def _parse_iso_utc(ts: str) -> float:
    cleaned = ts.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def decapsulate_and_decrypt(
    kem_state: EphemeralKEMState,
    eph_pk_p256_spki_b64: str,
    ct_mlkem768_b64: Optional[str],
    nonce_b64: str,
    ciphertext_b64: str,
    timestamp_utc: str,
) -> tuple[dict[str, Any], str, str]:
    now = time.time()
    req_ts = _parse_iso_utc(timestamp_utc)
    if abs(now - req_ts) > 120.0:
        raise ValueError("Request timestamp outside allowed replay window")

    client_spki = base64.b64decode(eph_pk_p256_spki_b64)
    client_pub = load_der_public_key(client_spki)
    if not isinstance(client_pub, ec.EllipticCurvePublicKey):
        raise ValueError("Invalid client ECDH public key")
    ecdh_shared = bytearray(kem_state.p256_private_key.exchange(ec.ECDH(), client_pub))

    # Fail-closed PQC check: prevent silent quantum downgrade when ML-KEM-768 is active
    if HAS_MLKEM and kem_state.mlkem_secret_buf is not None:
        if not ct_mlkem768_b64 and not ALLOW_CLASSICAL_FALLBACK:
            secure_zeroize(ecdh_shared)
            raise ValueError("Post-quantum ML-KEM-768 ciphertext is mandatory; classical downgrade rejected")

    ct_bytes = b""
    mlkem_ss_buf: Optional[bytearray] = None
    try:
        if ct_mlkem768_b64 and HAS_MLKEM and ML_KEM_768 is not None and kem_state.mlkem_secret_buf is not None:
            ct_bytes = base64.b64decode(ct_mlkem768_b64)
            if len(ct_bytes) != 1088:
                raise ValueError("Invalid ML-KEM-768 ciphertext length")
            mlkem_ss_buf = bytearray(ML_KEM_768.decaps(bytes(kem_state.mlkem_secret_buf), ct_bytes))
            ikm_buf = bytearray(ecdh_shared) + mlkem_ss_buf
            used_mode = "Hybrid ECDH P-256 + NIST FIPS 203 ML-KEM-768 (Bound Combiner)"
        else:
            ikm_buf = bytearray(ecdh_shared)
            used_mode = "ECDH-P256 (Dev Fallback)"

        # Bound Hybrid KEM Combiner (X-Wing / IETF transcript binding):
        # salt = SHA256(session_id || client_p256_spki || server_p256_spki || ct_mlkem768)
        transcript = hashlib.sha256()
        transcript.update(kem_state.session_id.encode("utf-8"))
        transcript.update(client_spki)
        transcript.update(kem_state.p256_public_spki_bytes)
        transcript.update(ct_bytes)
        salt = transcript.digest()

        k_enc = HKDF(algorithm=SHA256(), length=32, salt=salt, info=b"KavachAI-v4-PayloadEnc").derive(bytes(ikm_buf))
        k_auth_bytes = HKDF(algorithm=SHA256(), length=32, salt=salt, info=b"KavachAI-v4-SessionAuth").derive(bytes(ikm_buf))
        k_auth = base64.urlsafe_b64encode(k_auth_bytes).decode("ascii").rstrip("=")

        nonce = base64.b64decode(nonce_b64)
        ciphertext = base64.b64decode(ciphertext_b64)
        aad = f"kavachai:v4|{kem_state.session_id}|{timestamp_utc}".encode("utf-8")

        plaintext = AESGCM(k_enc).decrypt(nonce, ciphertext, aad)
        payload = json.loads(plaintext.decode("utf-8"))
        secure_zeroize(ikm_buf)
        return payload, k_auth, used_mode
    finally:
        secure_zeroize(ecdh_shared)
        secure_zeroize(mlkem_ss_buf)


class MLDSASignerService:
    """Thread-safe ML-DSA-65 signer supporting persistent seed via KAVACH_SIGNING_SEED_B64."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        seed_b64 = os.getenv("KAVACH_SIGNING_SEED_B64", "").strip()
        seed_bytes: Optional[bytes] = None
        if seed_b64:
            try:
                raw_seed = base64.b64decode(seed_b64)
                if len(raw_seed) >= 32:
                    seed_bytes = raw_seed[:32]
            except Exception:
                seed_bytes = None

        if HAS_MLDSA and ML_DSA_65 is not None:
            if seed_bytes is not None and hasattr(ML_DSA_65, "key_derive"):
                pk, sk = ML_DSA_65.key_derive(seed_bytes)
            else:
                pk, sk = ML_DSA_65.keygen()
            self._pk_bytes = bytes(pk)
            self._sk_buf: Optional[bytearray] = bytearray(sk)
            self._ed_priv = None
            self.algorithm = "ML-DSA-65"
        else:
            if seed_bytes is not None:
                self._ed_priv = ed25519.Ed25519PrivateKey.from_private_bytes(seed_bytes[:32])
            else:
                self._ed_priv = ed25519.Ed25519PrivateKey.generate()
            self._pk_bytes = self._ed_priv.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
            self._sk_buf = None
            self.algorithm = "Ed25519-DEV-FALLBACK"

        self.public_key_sha256 = hashlib.sha256(self._pk_bytes).hexdigest()
        self.kid = f"kvc-key-{self.public_key_sha256[:12]}"
        self.persistent_key = seed_bytes is not None

    @property
    def public_key_b64(self) -> str:
        return base64.b64encode(self._pk_bytes).decode("ascii")

    def jwks_document(self) -> dict[str, Any]:
        return {
            "keys": [
                {
                    "kid": self.kid,
                    "alg": self.algorithm,
                    "use": "sig",
                    "public_key_b64": self.public_key_b64,
                    "public_key_sha256": self.public_key_sha256,
                    "persistent": self.persistent_key,
                }
            ]
        }

    def sign(self, message: bytes) -> str:
        with self._lock:
            if self.algorithm == "ML-DSA-65" and ML_DSA_65 is not None and self._sk_buf is not None:
                sig = ML_DSA_65.sign(bytes(self._sk_buf), message)
                return base64.b64encode(bytes(sig)).decode("ascii")
            assert self._ed_priv is not None
            return base64.b64encode(self._ed_priv.sign(message)).decode("ascii")

    def shutdown(self) -> None:
        with self._lock:
            secure_zeroize(self._sk_buf)
            self._sk_buf = None
            self._ed_priv = None
