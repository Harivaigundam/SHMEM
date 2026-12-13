"""Ring 3 GCP Cloud KMS EnvelopeEncryptor (1 DEK/user + local AES-256-GCM + O(1) erasure)."""

from __future__ import annotations

import asyncio
import base64
import os
from typing import Any, Protocol, runtime_checkable

from shmemgraph.application.ports import EncryptedPayload


@runtime_checkable
class WrappedDEKStore(Protocol):
    """Persistence contract for KMS-wrapped per-user DEK ciphertexts."""

    async def get_wrapped_dek(self, uid: str) -> bytes | None:
        ...

    async def put_wrapped_dek(self, uid: str, wrapped_dek: bytes) -> None:
        ...

    async def delete_wrapped_dek(self, uid: str) -> None:
        ...


class InMemoryWrappedDEKStore:
    """In-memory wrapped DEK store for tests and single-node dev."""

    def __init__(self) -> None:
        self._deks: dict[str, bytes] = {}

    async def get_wrapped_dek(self, uid: str) -> bytes | None:
        return self._deks.get(uid)

    async def put_wrapped_dek(self, uid: str, wrapped_dek: bytes) -> None:
        self._deks[uid] = wrapped_dek

    async def delete_wrapped_dek(self, uid: str) -> None:
        self._deks.pop(uid, None)


class FirestoreWrappedDEKStore:
    """Stores KMS-wrapped DEKs in Firestore at ``users/{uid}/security/dek``."""

    def __init__(
        self,
        *,
        client: Any,
        root_collection: str = "users",
    ) -> None:
        self._client = client
        self._root = root_collection

    def _doc_ref(self, uid: str) -> Any:
        return self._client.collection(self._root).document(uid).collection("security").document(
            "dek"
        )

    async def get_wrapped_dek(self, uid: str) -> bytes | None:
        snap = await self._doc_ref(uid).get()
        if not snap.exists:
            return None
        data = snap.to_dict()
        if not data or "wrapped_dek_b64" not in data:
            return None
        return base64.b64decode(data["wrapped_dek_b64"])

    async def put_wrapped_dek(self, uid: str, wrapped_dek: bytes) -> None:
        await self._doc_ref(uid).set(
            {"wrapped_dek_b64": base64.b64encode(wrapped_dek).decode("ascii")}
        )

    async def delete_wrapped_dek(self, uid: str) -> None:
        await self._doc_ref(uid).delete()


class CloudKMSEncryptor:
    """GCP Cloud KMS envelope encryptor (1 KMS call/user, local AES-256-GCM per fact).

    - Mint/unwrap runs via Cloud KMS with AAD ``dek:{uid}`` (offloaded via ``asyncio.to_thread``).
    - Fact & summary encryption runs locally in-process using AES-256-GCM bound to
      ``fact:{uid}`` or ``summary:{uid}``.
    - ``destroy_user_dek(uid)`` deletes the wrapped DEK in O(1) (< 20 ms) for instant
      cryptographic erasure on Forget All.
    """

    def __init__(
        self,
        *,
        kms_key_name: str,
        dek_store: WrappedDEKStore,
        kms_client: Any | None = None,
    ) -> None:
        try:
            from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        except ImportError as exc:  # pragma: no cover - when cryptography absent
            raise ImportError(
                "CloudKMSEncryptor requires cryptography for local AES-256-GCM. "
                "Install with: pip install 'shmemgraph[gcp,local]'"
            ) from exc

        if kms_client is None:  # pragma: no cover - real GCP SDK lazy import
            try:
                from google.cloud import kms
            except ImportError as exc:
                raise ImportError(
                    "CloudKMSEncryptor requires google-cloud-kms. "
                    "Install with: pip install 'shmemgraph[gcp]'"
                ) from exc
            kms_client = kms.KeyManagementServiceClient()

        self._aesgcm_cls = AESGCM
        self._kms_key_name = kms_key_name
        self._kms = kms_client
        self._dek_store = dek_store

    async def get_or_create_user_dek(self, uid: str) -> bytearray:
        """Unwrap existing user DEK or mint+wrap a fresh 32-byte DEK (1 KMS call/user)."""
        aad = f"dek:{uid}".encode()
        wrapped = await self._dek_store.get_wrapped_dek(uid)

        if wrapped is None:
            raw_dek = os.urandom(32)
            resp = await asyncio.to_thread(
                self._kms.encrypt,
                request={
                    "name": self._kms_key_name,
                    "plaintext": raw_dek,
                    "additional_authenticated_data": aad,
                },
            )
            await self._dek_store.put_wrapped_dek(uid, bytes(resp.ciphertext))
            return bytearray(raw_dek)

        resp = await asyncio.to_thread(
            self._kms.decrypt,
            request={
                "name": self._kms_key_name,
                "ciphertext": wrapped,
                "additional_authenticated_data": aad,
            },
        )
        return bytearray(resp.plaintext)

    def encrypt_text(self, plaintext: str, *, dek: bytearray, aad: str) -> EncryptedPayload:
        nonce = os.urandom(12)
        cipher = self._aesgcm_cls(bytes(dek))
        ct = cipher.encrypt(nonce, plaintext.encode("utf-8"), aad.encode("utf-8"))
        return EncryptedPayload(ciphertext=ct, nonce=nonce, key_version="v1")

    def decrypt_text(self, payload: EncryptedPayload, *, dek: bytearray, aad: str) -> str:
        cipher = self._aesgcm_cls(bytes(dek))
        pt = cipher.decrypt(payload.nonce, payload.ciphertext, aad.encode("utf-8"))
        return pt.decode("utf-8")

    async def destroy_user_dek(self, uid: str) -> None:
        """O(1) Cryptographic Erasure: delete the user's wrapped DEK immediately."""
        await self._dek_store.delete_wrapped_dek(uid)
