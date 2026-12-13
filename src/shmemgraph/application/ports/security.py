"""Ring 2 envelope encryption port (1 Cloud KMS DEK/user or local AES-GCM)."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field


class EncryptedPayload(BaseModel):
    """Authenticated ciphertext envelope bound to user-scoped AAD."""

    model_config = ConfigDict(frozen=True)

    ciphertext: bytes
    nonce: bytes = Field(min_length=12)
    key_version: str = "v1"


@runtime_checkable
class EnvelopeEncryptor(Protocol):
    """Per-user DEK envelope encryptor supporting O(1) cryptographic erasure."""

    async def get_or_create_user_dek(self, uid: str) -> bytearray:
        """Return plaintext DEK as mutable ``bytearray`` (1 KMS unwrap/user; caller zero-fills)."""
        ...

    def encrypt_text(self, plaintext: str, *, dek: bytearray, aad: str) -> EncryptedPayload:
        """Encrypt ``plaintext`` locally with ``dek`` bound to ``aad`` (e.g. ``fact:{uid}``)."""
        ...

    def decrypt_text(self, payload: EncryptedPayload, *, dek: bytearray, aad: str) -> str:
        """Decrypt ``payload`` locally with ``dek`` and verify ``aad``."""
        ...

    async def destroy_user_dek(self, uid: str) -> None:
        """Destroy the user's DEK immediately for O(1) cryptographic erasure (Forget All)."""
        ...
