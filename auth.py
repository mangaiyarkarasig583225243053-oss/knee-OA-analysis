"""
auth.py
-------
Simple, dependency-free authentication using PBKDF2-HMAC-SHA256 password
hashing (hashlib + secrets, both standard library). Good enough for an
internal prototype; swap for a proper identity provider (OAuth/SSO) before
any real clinical deployment.
"""

import hashlib
import secrets

import database as db

PBKDF2_ITERATIONS = 200_000


def _hash_password(password: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), bytes.fromhex(salt), PBKDF2_ITERATIONS
    ).hex()


def register_user(username: str, password: str, full_name: str = "", role: str = "clinician"):
    username = username.strip()
    if not username or not password:
        return False, "Username and password are required."
    if len(password) < 6:
        return False, "Password must be at least 6 characters."
    if db.username_exists(username):
        return False, "That username is already taken."

    salt = secrets.token_hex(16)
    password_hash = _hash_password(password, salt)
    db.create_user(username, password_hash, salt, full_name, role)
    return True, "Account created successfully."


def verify_login(username: str, password: str):
    user = db.get_user(username.strip())
    if not user:
        return False, "No account found with that username.", None
    candidate = _hash_password(password, user["salt"])
    if secrets.compare_digest(candidate, user["password_hash"]):
        return True, "Login successful.", user
    return False, "Incorrect password.", None
