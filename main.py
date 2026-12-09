from __future__ import annotations

import asyncio
import base64
import os
import threading
import time
from collections import defaultdict
from contextlib import asynccontextmanager
from typing import Any, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from crypto_core import MLDSASignerService, decapsulate_and_decrypt
from pipeline import (
    DecryptedScanPayload,
    FindingItem,
    SESSION_TTL_SECONDS,
    SignedForensicReport,
    VolatileSessionRecord,
    build_signed_report,
    ephemeral_images,
    face_engine,
    render_forensic_pdf_bytes,
    run_autonomous_pipeline,
    utc_now_iso,
    vault,
)

signer_service = MLDSASignerService()
CORS_ORIGINS = [
    o.strip()
    for o in os.getenv(
        "KAVACH_CORS_ORIGINS",
        "https://kavachagi.netlify.app,https://kavachai.netlify.app,http://localhost:5173,http://127.0.0.1:5173",
    ).split(",")
    if o.strip()
]

MAX_BODY_BYTES = 6 * 1024 * 1024  # 6 MB payload cap
RATE_LIMIT_MAX_SCANS = int(os.getenv("KAVACH_RATE_LIMIT_PER_HOUR", "15"))
_rate_lock = threading.Lock()
_rate_hits: dict[str, list[float]] = defaultdict(list)


def _check_rate_limit(client_ip: str) -> None:
    now = time.monotonic()
    with _rate_lock:
        recent = [t for t in _rate_hits[client_ip] if now - t < 3600.0]
        if len(recent) >= RATE_LIMIT_MAX_SCANS:
            raise HTTPException(status_code=429, detail="Rate limit exceeded. Please try again later.")
        recent.append(now)
        _rate_hits[client_ip] = recent


class HandshakeResponse(BaseModel):
    session_id: str
    server_pk_p256_spki_b64: str
    server_pk_mlkem768_b64: str
    pqc_mode: str
    signing_alg: str
    signer_kid: str
    server_signing_pk_b64: str
    server_signing_pk_sha256: str
    liveness_challenge: list[str]
    issued_at_utc: str
    ttl_seconds: int


class ScanInitiateRequest(BaseModel):
    session_id: str = Field(..., min_length=16, max_length=128)
    eph_pk_p256_spki_b64: str
    ct_mlkem768_b64: Optional[str] = None
    nonce_b64: str
    ciphertext_b64: str
    timestamp_utc: str


class MarkFindingRequest(BaseModel):
    marked_as_mine: bool


@asynccontextmanager
async def lifespan(_app: FastAPI):
    yield
    vault.purge_all()
    signer_service.shutdown()


app = FastAPI(title="KavachAI v4 — Hardened Post-Quantum Visual Identity Defense API", version="4.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-Session-ID"],
)


@app.middleware("http")
async def security_and_size_middleware(request: Request, call_next):
    cl = request.headers.get("content-length")
    if cl and cl.isdigit() and int(cl) > MAX_BODY_BYTES:
        return Response(content='{"detail":"Payload exceeds 6 MB security limit"}', status_code=413, media_type="application/json")
    resp = await call_next(request)
    resp.headers["Cache-Control"] = "no-store, max-age=0"
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["X-Frame-Options"] = "DENY"
    resp.headers["Referrer-Policy"] = "no-referrer"
    return resp


def _bearer(auth: Optional[str]) -> Optional[str]:
    if not auth:
        return None
    parts = auth.strip().split(" ", 1)
    return parts[1].strip() if len(parts) == 2 and parts[0].lower() == "bearer" else None


def require_session(
    x_session_id: Optional[str] = Header(default=None, alias="X-Session-ID"),
    authorization: Optional[str] = Header(default=None, alias="Authorization"),
) -> VolatileSessionRecord:
    token = _bearer(authorization)
    if not x_session_id or not token:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing session credentials")
    rec = vault.get_authenticated(x_session_id, token)
    if rec is None:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Invalid or purged session")
    return rec


@app.get("/health")
async def health() -> dict[str, Any]:
    has_serp = bool(os.getenv("SERPAPI_KEY", "").strip())
    has_se = bool(os.getenv("SIGHTENGINE_API_USER", "").strip() and os.getenv("SIGHTENGINE_API_SECRET", "").strip())
    return {
        "status": "ok",
        "version": "4.0.0",
        "storage": "volatile-ram-only",
        "neural_face_engine": "opencv-yunet-sface-128d" if face_engine.available else "fallback",
        "reverse_image_ready": has_serp,
        "deepfake_api_ready": has_se,
        "signing_alg": signer_service.algorithm,
        "signer_kid": signer_service.kid,
    }


@app.get("/.well-known/kavach-keys.json")
async def well_known_keys() -> dict[str, Any]:
    return signer_service.jwks_document()


@app.get("/v1/ephemeral/{token}.jpg")
async def ephemeral_image(token: str) -> Response:
    # Pop-on-first-read (15s TTL) so raw victim photo is erased immediately after Google Lens fetches it
    img = ephemeral_images.pop(token)
    if img is None:
        raise HTTPException(status_code=404, detail="Ephemeral image expired or already consumed")
    return Response(content=img, media_type="image/jpeg")


@app.get("/v1/crypto/handshake", response_model=HandshakeResponse)
async def handshake() -> HandshakeResponse:
    rec = vault.create_handshake_session()
    assert rec.kem_state is not None
    return HandshakeResponse(
        session_id=rec.session_id,
        server_pk_p256_spki_b64=base64.b64encode(rec.kem_state.p256_public_spki_bytes).decode("ascii"),
        server_pk_mlkem768_b64=base64.b64encode(rec.kem_state.mlkem_public_bytes).decode("ascii"),
        pqc_mode=rec.kem_state.pqc_mode,
        signing_alg=signer_service.algorithm,
        signer_kid=signer_service.kid,
        server_signing_pk_b64=signer_service.public_key_b64,
        server_signing_pk_sha256=signer_service.public_key_sha256,
        liveness_challenge=rec.liveness_challenge,
        issued_at_utc=utc_now_iso(),
        ttl_seconds=SESSION_TTL_SECONDS,
    )


@app.post("/v1/scan/initiate")
async def initiate_scan(req: ScanInitiateRequest, request: Request) -> dict[str, str]:
    client_ip = request.client.host if request.client else "unknown"
    _check_rate_limit(client_ip)

    rec = vault.get_for_initiate(req.session_id)
    if rec is None or rec.kem_state is None:
        raise HTTPException(status_code=404, detail="Session expired. Please start a fresh scan.")
    try:
        decrypted, k_auth, pqc_mode = decapsulate_and_decrypt(
            kem_state=rec.kem_state,
            eph_pk_p256_spki_b64=req.eph_pk_p256_spki_b64,
            ct_mlkem768_b64=req.ct_mlkem768_b64,
            nonce_b64=req.nonce_b64,
            ciphertext_b64=req.ciphertext_b64,
            timestamp_utc=req.timestamp_utc,
        )
        payload = (
            DecryptedScanPayload.model_validate(decrypted)
            if hasattr(DecryptedScanPayload, "model_validate")
            else DecryptedScanPayload.parse_obj(decrypted)
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Secure envelope error: {exc}") from exc
    finally:
        if rec.kem_state is not None:
            rec.kem_state.wipe()
            rec.kem_state = None

    if not payload.liveness_challenge_passed or not payload.liveness_selfie_b64:
        raise HTTPException(status_code=403, detail="Server-verified biometric liveness frame is required")

    # Server-side liveness anti-spoof + anti-stalking face verification
    try:
        lv1 = base64.b64decode(payload.liveness_selfie_b64)
        lv2 = base64.b64decode(payload.liveness_frame2_b64) if payload.liveness_frame2_b64 else None
        lv_ok, lv_msg = await asyncio.to_thread(face_engine.check_liveness_frames, lv1, lv2)
        if not lv_ok:
            raise HTTPException(status_code=403, detail=lv_msg)
        rec.liveness_server_check = lv_msg

        # Anti-stalking check in SELF_PROTECTION mode when both photos contain human faces
        if (
            payload.target_subject.scan_mode == "SELF_PROTECTION"
            and face_engine.available
            and payload.reference_photo_b64
        ):
            ref_bytes = base64.b64decode(payload.reference_photo_b64)
            f_selfie = await asyncio.to_thread(face_engine.extract_embedding, lv1)
            f_ref = await asyncio.to_thread(face_engine.extract_embedding, ref_bytes)
            if f_selfie is not None and f_ref is not None:
                cos_self = face_engine.cosine_similarity(f_selfie, f_ref)
                if cos_self < 0.32:
                    raise HTTPException(
                        status_code=403,
                        detail="Anti-stalking guard: Live camera face does not match the uploaded reference portrait. Use Authorized Victim Scan if protecting someone else.",
                    )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Biometric verification failed: {exc}") from exc

    rec.k_auth_token = k_auth
    rec.pqc_transport_mode = pqc_mode
    rec.status = "QUEUED"
    asyncio.create_task(run_autonomous_pipeline(rec, payload, signer_service))
    return {"session_id": rec.session_id, "status": "QUEUED", "pqc_mode": pqc_mode, "accepted_at_utc": utc_now_iso()}


@app.get("/v1/scan/status")
async def scan_status(rec: VolatileSessionRecord = Depends(require_session)) -> dict[str, Any]:
    active = [f for f in rec.findings if not f.marked_as_mine]
    high = [f for f in active if f.severity in {"CRITICAL", "HIGH"}]
    return {
        "session_id": rec.session_id,
        "status": rec.status,
        "overall_progress": rec.overall_progress,
        "pqc_transport_mode": rec.pqc_transport_mode,
        "reverse_image_engine": rec.reverse_image_engine,
        "reverse_image_notice": rec.reverse_image_notice,
        "platforms_checked": rec.platforms_checked,
        "agents": [a.model_dump() if hasattr(a, "model_dump") else a.dict() for a in rec.agents],
        "findings_count": len(active),
        "high_risk_count": len(high),
    }


@app.get("/v1/scan/findings", response_model=list[FindingItem])
async def scan_findings(rec: VolatileSessionRecord = Depends(require_session)) -> list[FindingItem]:
    return list(rec.findings)


@app.get("/v1/scan/thumb/{finding_id}")
async def proxied_finding_thumb(finding_id: str, rec: VolatileSessionRecord = Depends(require_session)) -> Response:
    buf = rec.proxied_thumbs.get(finding_id)
    if not buf:
        raise HTTPException(status_code=404, detail="Thumbnail unavailable")
    return Response(content=bytes(buf), media_type="image/jpeg")


@app.patch("/v1/scan/findings/{finding_id}", response_model=FindingItem)
async def mark_finding(
    finding_id: str,
    body: MarkFindingRequest,
    rec: VolatileSessionRecord = Depends(require_session),
) -> FindingItem:
    for item in rec.findings:
        if item.finding_id == finding_id:
            item.marked_as_mine = body.marked_as_mine
            if rec.status == "COMPLETED":
                rec.signed_report = build_signed_report(rec, signer_service)
            return item
    raise HTTPException(status_code=404, detail="Finding not found")


@app.get("/v1/scan/report.json", response_model=SignedForensicReport)
async def report_json(rec: VolatileSessionRecord = Depends(require_session)) -> SignedForensicReport:
    if rec.signed_report is None:
        raise HTTPException(status_code=409, detail="Report not ready")
    return rec.signed_report


@app.get("/v1/scan/report.pdf")
async def report_pdf(rec: VolatileSessionRecord = Depends(require_session)) -> Response:
    if rec.signed_report is None:
        raise HTTPException(status_code=409, detail="Report not ready")
    pdf = render_forensic_pdf_bytes(rec, rec.signed_report)
    fname = f"{rec.signed_report.attestation.report_id}_face_verified.pdf"
    return Response(
        content=pdf,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


@app.delete("/v1/scan/purge")
async def purge(
    x_session_id: Optional[str] = Header(default=None, alias="X-Session-ID"),
    authorization: Optional[str] = Header(default=None, alias="Authorization"),
) -> dict[str, str]:
    token = _bearer(authorization)
    if not x_session_id or not token or not vault.purge_authenticated(x_session_id, token):
        raise HTTPException(status_code=403, detail="Invalid or already purged session")
    return {"status": "PURGED"}
