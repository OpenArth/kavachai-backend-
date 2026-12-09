from __future__ import annotations

import asyncio
import base64
import os
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Response, status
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
    render_forensic_pdf_bytes,
    run_autonomous_pipeline,
    utc_now_iso,
    vault,
)

signer_service = MLDSASignerService()
CORS_ORIGINS = [
    o.strip()
    for o in os.getenv("KAVACH_CORS_ORIGINS", "https://kavachagi.netlify.app,http://localhost:5173").split(",")
    if o.strip()
]


class HandshakeResponse(BaseModel):
    session_id: str
    server_pk_x25519_b64: str
    server_pk_p256_spki_b64: str
    server_pk_mlkem768_b64: str
    pqc_mode: str
    signing_alg: str
    server_signing_pk_b64: str
    issued_at_utc: str
    ttl_seconds: int


class ScanInitiateRequest(BaseModel):
    session_id: str = Field(..., min_length=16, max_length=128)
    eph_pk_x25519_b64: Optional[str] = None
    eph_pk_p256_spki_b64: Optional[str] = None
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


app = FastAPI(title="KavachAI v1.2 — Live Social & Web Identity Shield API", version="1.2.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-Session-ID"],
)


@app.middleware("http")
async def security_headers(request, call_next):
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
async def health() -> dict[str, str]:
    return {
        "status": "ok",
        "storage": "volatile-ram-only",
        "osint_mode": "live-16-platform-and-web-search",
        "signing_alg": signer_service.algorithm,
    }


@app.get("/v1/crypto/handshake", response_model=HandshakeResponse)
async def handshake() -> HandshakeResponse:
    rec = vault.create_handshake_session()
    assert rec.kem_state is not None
    return HandshakeResponse(
        session_id=rec.session_id,
        server_pk_x25519_b64=base64.b64encode(rec.kem_state.x25519_public_bytes).decode("ascii"),
        server_pk_p256_spki_b64=base64.b64encode(rec.kem_state.p256_public_spki_bytes).decode("ascii"),
        server_pk_mlkem768_b64=base64.b64encode(rec.kem_state.mlkem_public_bytes).decode("ascii"),
        pqc_mode=rec.kem_state.pqc_mode,
        signing_alg=signer_service.algorithm,
        server_signing_pk_b64=signer_service.public_key_b64,
        issued_at_utc=utc_now_iso(),
        ttl_seconds=SESSION_TTL_SECONDS,
    )


@app.post("/v1/scan/initiate")
async def initiate_scan(req: ScanInitiateRequest) -> dict[str, str]:
    rec = vault.get_for_initiate(req.session_id)
    if rec is None or rec.kem_state is None:
        raise HTTPException(status_code=404, detail="Session expired. Please start a fresh scan.")
    try:
        decrypted, k_auth = decapsulate_and_decrypt(
            kem_state=rec.kem_state,
            eph_pk_x25519_b64=req.eph_pk_x25519_b64,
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

    if not payload.liveness_challenge_passed:
        raise HTTPException(status_code=403, detail="Liveness verification is required")

    rec.k_auth_token = k_auth
    rec.status = "QUEUED"
    asyncio.create_task(run_autonomous_pipeline(rec, payload, signer_service))
    return {"session_id": rec.session_id, "status": "QUEUED", "accepted_at_utc": utc_now_iso()}


@app.get("/v1/scan/status")
async def scan_status(rec: VolatileSessionRecord = Depends(require_session)) -> dict:
    active = [f for f in rec.findings if not f.marked_as_mine]
    high = [f for f in active if f.severity in {"CRITICAL", "HIGH"}]
    return {
        "session_id": rec.session_id,
        "status": rec.status,
        "overall_progress": rec.overall_progress,
        "liveness_wiped_ms": rec.liveness_wiped_ms,
        "reference_photo_wiped": rec.reference_photo_wiped,
        "platforms_checked": rec.platforms_checked,
        "agents": [a.model_dump() if hasattr(a, "model_dump") else a.dict() for a in rec.agents],
        "findings_count": len(active),
        "high_risk_count": len(high),
    }


@app.get("/v1/scan/findings", response_model=list[FindingItem])
async def scan_findings(rec: VolatileSessionRecord = Depends(require_session)) -> list[FindingItem]:
    return list(rec.findings)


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
    pdf = render_forensic_pdf_bytes(rec.signed_report)
    return Response(
        content=pdf,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{rec.signed_report.attestation.report_id}.pdf"'},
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
