"""Ring 3 LocalAESEncryptor: real AES-256-GCM envelope encryption with per-user DEKs."""

from __future__ import annotations

import os

from shmemgraph.application.ports import EncryptedPayload


class LocalAESEncryptor:
    """Local AES-256-GCM EnvelopeEncryptor with AAD binding & O(1) DEK destruction."""

    def __init__(self, *, master_kek: bytes | None = None) -> None:
        try:
            from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        except ImportError as exc:  # pragma: no cover - when [local] extra not installed
            raise ImportError(
                "LocalAESEncryptor requires cryptography. "
                "Install with: pip install 'shmemgraph[local]'"
            ) from exc

        self._aesgcm_cls = AESGCM
        self._kek = master_kek if master_kek is not None else os.urandom(32)
        if len(self._kek) != 32:
            raise ValueError("master_kek must be exactly 32 bytes (AES-256).")
        # Stores wrapped DEKs: uid -> (nonce, wrapped_ciphertext).
        self._wrapped_deks: dict[str, tuple[bytes, bytes]] = {}

    async def get_or_create_user_dek(self, uid: str) -> bytearray:
        """Unwrap or mint a 32-byte per-user DEK and return a fresh mutable bytearray copy."""
        kek_cipher = self._aesgcm_cls(self._kek)
        aad = f"dek:{uid}".encode()
        wrapped = self._wrapped_deks.get(uid)
        if wrapped is None:
            raw_dek = os.urandom(32)
            nonce = os.urandom(12)
            wrapped_ct = kek_cipher.encrypt(nonce, raw_dek, aad)
            self._wrapped_deks[uid] = (nonce, wrapped_ct)
            return bytearray(raw_dek)

        nonce, wrapped_ct = wrapped
        plain_dek = kek_cipher.decrypt(nonce, wrapped_ct, aad)
        return bytearray(plain_dek)

    def encrypt_text(self, plaintext: str, *, dek: bytearray, aad: str) -> EncryptedPayload:
        """Encrypt ``plaintext`` with AES-256-GCM bound to ``aad``."""
        nonce = os.urandom(12)
        cipher = self._aesgcm_cls(bytes(dek))
        ciphertext = cipher.encrypt(nonce, plaintext.encode("utf-8"), aad.encode("utf-8"))
        return EncryptedPayload(ciphertext=ciphertext, nonce=nonce, key_version="v1")

    def decrypt_text(self, payload: EncryptedPayload, *, dek: bytearray, aad: str) -> str:
        """Authenticate ``aad`` and decrypt ``payload`` with AES-256-GCM."""
        cipher = self._aesgcm_cls(bytes(dek))
        plaintext_bytes = cipher.decrypt(
            payload.nonce,
            payload.ciphertext,
            aad.encode("utf-8"),
        )
        return plaintext_bytes.decode("utf-8")

    async def destroy_user_dek(self, uid: str) -> None:
        """O(1) Cryptographic Erasure: immediately drop the user's wrapped DEK."""
        self._wrapped_deks.pop(uid, None)
