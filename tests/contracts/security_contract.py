"""Shared Liskov Substitution contract assertions for EnvelopeEncryptor ports."""

from __future__ import annotations

import pytest

from shmemgraph.application.ports import EncryptedPayload, EnvelopeEncryptor


async def assert_encryptor_contract(encryptor: EnvelopeEncryptor) -> None:
    """Verify AES-GCM roundtrip, AAD cross-user isolation, tamper detection & O(1) erasure."""
    dek_u1 = await encryptor.get_or_create_user_dek("u_sec_1")
    assert isinstance(dek_u1, bytearray)
    assert len(dek_u1) == 32

    plaintext = "Severe allergy to Sulfamethoxazole (Mysore ER 2018-09)"
    payload = encryptor.encrypt_text(plaintext, dek=dek_u1, aad="fact:u_sec_1")
    assert isinstance(payload, EncryptedPayload)
    assert plaintext.encode("utf-8") not in payload.ciphertext

    # Exact roundtrip succeeds
    assert encryptor.decrypt_text(payload, dek=dek_u1, aad="fact:u_sec_1") == plaintext

    # AAD cross-user isolation: wrong AAD MUST fail authentication!
    with pytest.raises(Exception):  # noqa: B017 - concrete exception varies by crypto backend
        encryptor.decrypt_text(payload, dek=dek_u1, aad="fact:u_sec_2")

    # Tampered ciphertext MUST fail authentication!
    tampered = EncryptedPayload(
        ciphertext=bytes([payload.ciphertext[0] ^ 0xFF]) + payload.ciphertext[1:],
        nonce=payload.nonce,
        key_version=payload.key_version,
    )
    with pytest.raises(Exception):  # noqa: B017
        encryptor.decrypt_text(tampered, dek=dek_u1, aad="fact:u_sec_1")

    # Zero-filling caller's DEK copy must NOT corrupt the encryptor's stored wrapped key!
    for i in range(len(dek_u1)):
        dek_u1[i] = 0
    dek_u1_fresh = await encryptor.get_or_create_user_dek("u_sec_1")
    assert encryptor.decrypt_text(payload, dek=dek_u1_fresh, aad="fact:u_sec_1") == plaintext

    # O(1) Cryptographic Erasure: destroying DEK makes old ciphertext permanently unreadable!
    await encryptor.destroy_user_dek("u_sec_1")
    dek_after_destroy = await encryptor.get_or_create_user_dek("u_sec_1")
    assert bytes(dek_after_destroy) != bytes(dek_u1_fresh)
    with pytest.raises(Exception):  # noqa: B017
        encryptor.decrypt_text(payload, dek=dek_after_destroy, aad="fact:u_sec_1")
