from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, Union
from uuid import uuid4

import base64
import hashlib
import json
import os
import secrets


try:
    from cryptography.fernet import Fernet
    from cryptography.hazmat.primitives import hashes, padding
    from cryptography.hazmat.primitives.asymmetric import rsa, padding as asym_padding
    from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
    from cryptography.hazmat.backends import default_backend
    CRYPTOGRAPHY_AVAILABLE = True
except ImportError:
    CRYPTOGRAPHY_AVAILABLE = False


class EncryptionAlgorithm(Enum):
    AES_256_CBC = "AES-256-CBC"
    AES_256_GCM = "AES-256-GCM"
    FERNET = "fernet"
    RSA_2048 = "RSA-2048"
    RSA_4096 = "RSA-4096"


class HashAlgorithm(Enum):
    SHA_256 = "SHA-256"
    SHA_384 = "SHA-384"
    SHA_512 = "SHA-512"
    SHA3_256 = "SHA3-256"
    BLAKE2B = "BLAKE2b"


@dataclass
class EncryptedData:
    ciphertext: bytes
    iv: Optional[bytes] = None
    tag: Optional[bytes] = None
    algorithm: str = ""
    key_id: str = ""
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "ciphertext": base64.b64encode(self.ciphertext).decode(),
            "iv": base64.b64encode(self.iv).decode() if self.iv else None,
            "tag": base64.b64encode(self.tag).decode() if self.tag else None,
            "algorithm": self.algorithm,
            "key_id": self.key_id,
            "timestamp": self.timestamp.isoformat(),
            "metadata": self.metadata,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EncryptedData":
        return cls(
            ciphertext=base64.b64decode(data["ciphertext"]),
            iv=base64.b64decode(data["iv"]) if data.get("iv") else None,
            tag=base64.b64decode(data["tag"]) if data.get("tag") else None,
            algorithm=data["algorithm"],
            key_id=data["key_id"],
            timestamp=datetime.fromisoformat(data["timestamp"]),
            metadata=data.get("metadata", {}),
        )


@dataclass
class HashResult:
    hash_value: str
    algorithm: str
    salt: Optional[str] = None
    timestamp: datetime = field(default_factory=datetime.now)
    
    def verify(self, data: str, salt: Optional[str] = None) -> bool:
        data_to_hash = data + (salt or self.salt or "")
        computed_hash = hashlib.new(self.algorithm, data_to_hash.encode()).hexdigest()
        return computed_hash == self.hash_value


class DataEncryptor:
    
    def __init__(
        self,
        algorithm: EncryptionAlgorithm = EncryptionAlgorithm.AES_256_GCM,
        key: Optional[bytes] = None,
    ):
        self.algorithm = algorithm
        self._key = key or self._generate_key()
        self._key_id = str(uuid4())
        self._initialize_cipher()
    
    def _generate_key(self) -> bytes:
        if self.algorithm == EncryptionAlgorithm.FERNET:
            return Fernet.generate_key()
        elif self.algorithm in [EncryptionAlgorithm.AES_256_CBC, EncryptionAlgorithm.AES_256_GCM]:
            return secrets.token_bytes(32)
        elif self.algorithm in [EncryptionAlgorithm.RSA_2048, EncryptionAlgorithm.RSA_4096]:
            key_size = 2048 if self.algorithm == EncryptionAlgorithm.RSA_2048 else 4096
            private_key = rsa.generate_private_key(
                public_exponent=65537,
                key_size=key_size,
                backend=default_backend()
            )
            return private_key
        return secrets.token_bytes(32)
    
    def _initialize_cipher(self) -> None:
        if self.algorithm == EncryptionAlgorithm.FERNET and CRYPTOGRAPHY_AVAILABLE:
            self._cipher = Fernet(self._key)
        else:
            self._cipher = None
    
    def encrypt(
        self,
        plaintext: Union[str, bytes, Dict[str, Any]],
        **kwargs,
    ) -> EncryptedData:
        if isinstance(plaintext, dict):
            plaintext_bytes = json.dumps(plaintext).encode()
        elif isinstance(plaintext, str):
            plaintext_bytes = plaintext.encode()
        else:
            plaintext_bytes = plaintext
        
        if self.algorithm == EncryptionAlgorithm.FERNET and CRYPTOGRAPHY_AVAILABLE:
            ciphertext = self._cipher.encrypt(plaintext_bytes)
            return EncryptedData(
                ciphertext=ciphertext,
                algorithm=self.algorithm.value,
                key_id=self._key_id,
            )
        
        elif self.algorithm == EncryptionAlgorithm.AES_256_GCM and CRYPTOGRAPHY_AVAILABLE:
            iv = secrets.token_bytes(12)
            cipher = Cipher(
                algorithms.AES(self._key),
                modes.GCM(iv),
                backend=default_backend()
            )
            encryptor = cipher.encryptor()
            ciphertext = encryptor.update(plaintext_bytes) + encryptor.finalize()
            
            return EncryptedData(
                ciphertext=ciphertext,
                iv=iv,
                tag=encryptor.tag,
                algorithm=self.algorithm.value,
                key_id=self._key_id,
            )
        
        elif self.algorithm == EncryptionAlgorithm.AES_256_CBC and CRYPTOGRAPHY_AVAILABLE:
            iv = secrets.token_bytes(16)
            padder = padding.PKCS7(128).padder()
            padded_data = padder.update(plaintext_bytes) + padder.finalize()
            
            cipher = Cipher(
                algorithms.AES(self._key),
                modes.CBC(iv),
                backend=default_backend()
            )
            encryptor = cipher.encryptor()
            ciphertext = encryptor.update(padded_data) + encryptor.finalize()
            
            return EncryptedData(
                ciphertext=ciphertext,
                iv=iv,
                algorithm=self.algorithm.value,
                key_id=self._key_id,
            )
        
        elif self.algorithm in [EncryptionAlgorithm.RSA_2048, EncryptionAlgorithm.RSA_4096] and CRYPTOGRAPHY_AVAILABLE:
            if isinstance(self._key, rsa.RSAPrivateKey):
                public_key = self._key.public_key()
                ciphertext = public_key.encrypt(
                    plaintext_bytes,
                    asym_padding.OAEP(
                        mgf=asym_padding.MGF1(algorithm=hashes.SHA256()),
                        algorithm=hashes.SHA256(),
                        label=None
                    )
                )
                return EncryptedData(
                    ciphertext=ciphertext,
                    algorithm=self.algorithm.value,
                    key_id=self._key_id,
                )
        
        return self._simple_encrypt(plaintext_bytes)
    
    def _simple_encrypt(self, plaintext_bytes: bytes) -> EncryptedData:
        key_bytes = self._key[:32]
        iv = secrets.token_bytes(16)
        
        ciphertext = bytearray()
        for i, byte in enumerate(plaintext_bytes):
            key_byte = key_bytes[i % len(key_bytes)]
            iv_byte = iv[i % len(iv)]
            ciphertext.append(byte ^ key_byte ^ iv_byte)
        
        return EncryptedData(
            ciphertext=bytes(ciphertext),
            iv=iv,
            algorithm="XOR-SIMPLE",
            key_id=self._key_id,
        )
    
    def decrypt(
        self,
        encrypted_data: EncryptedData,
        as_dict: bool = False,
    ) -> Union[str, bytes, Dict[str, Any]]:
        if encrypted_data.algorithm == EncryptionAlgorithm.FERNET.value and CRYPTOGRAPHY_AVAILABLE:
            plaintext_bytes = self._cipher.decrypt(encrypted_data.ciphertext)
        
        elif encrypted_data.algorithm == EncryptionAlgorithm.AES_256_GCM.value and CRYPTOGRAPHY_AVAILABLE:
            cipher = Cipher(
                algorithms.AES(self._key),
                modes.GCM(encrypted_data.iv, encrypted_data.tag),
                backend=default_backend()
            )
            decryptor = cipher.decryptor()
            plaintext_bytes = decryptor.update(encrypted_data.ciphertext) + decryptor.finalize()
        
        elif encrypted_data.algorithm == EncryptionAlgorithm.AES_256_CBC.value and CRYPTOGRAPHY_AVAILABLE:
            cipher = Cipher(
                algorithms.AES(self._key),
                modes.CBC(encrypted_data.iv),
                backend=default_backend()
            )
            decryptor = cipher.decryptor()
            padded_plaintext = decryptor.update(encrypted_data.ciphertext) + decryptor.finalize()
            
            unpadder = padding.PKCS7(128).unpadder()
            plaintext_bytes = unpadder.update(padded_plaintext) + unpadder.finalize()
        
        elif encrypted_data.algorithm in [EncryptionAlgorithm.RSA_2048.value, EncryptionAlgorithm.RSA_4096.value] and CRYPTOGRAPHY_AVAILABLE:
            if isinstance(self._key, rsa.RSAPrivateKey):
                plaintext_bytes = self._key.decrypt(
                    encrypted_data.ciphertext,
                    asym_padding.OAEP(
                        mgf=asym_padding.MGF1(algorithm=hashes.SHA256()),
                        algorithm=hashes.SHA256(),
                        label=None
                    )
                )
        else:
            plaintext_bytes = self._simple_decrypt(encrypted_data)
        
        try:
            plaintext_str = plaintext_bytes.decode()
            if as_dict:
                try:
                    return json.loads(plaintext_str)
                except json.JSONDecodeError:
                    return plaintext_str
            return plaintext_str
        except UnicodeDecodeError:
            return plaintext_bytes
    
    def _simple_decrypt(self, encrypted_data: EncryptedData) -> bytes:
        key_bytes = self._key[:32]
        iv = encrypted_data.iv if encrypted_data.iv else b'\x00' * 16
        
        plaintext = bytearray()
        for i, byte in enumerate(encrypted_data.ciphertext):
            key_byte = key_bytes[i % len(key_bytes)]
            iv_byte = iv[i % len(iv)]
            plaintext.append(byte ^ key_byte ^ iv_byte)
        
        return bytes(plaintext)
    
    def get_key_id(self) -> str:
        return self._key_id
    
    def rotate_key(self) -> str:
        old_key_id = self._key_id
        self._key = self._generate_key()
        self._key_id = str(uuid4())
        self._initialize_cipher()
        return old_key_id


class EncryptionManager:
    
    def __init__(self):
        self._encryptors: Dict[str, DataEncryptor] = {}
        self._key_rotation_schedule: Dict[str, datetime] = {}
        self._default_algorithm = EncryptionAlgorithm.AES_256_GCM
    
    def create_encryptor(
        self,
        key_id: Optional[str] = None,
        algorithm: Optional[EncryptionAlgorithm] = None,
    ) -> DataEncryptor:
        algorithm = algorithm or self._default_algorithm
        encryptor = DataEncryptor(algorithm=algorithm)
        actual_key_id = key_id or encryptor.get_key_id()
        self._encryptors[actual_key_id] = encryptor
        
        self._key_rotation_schedule[actual_key_id] = datetime.now()
        
        return encryptor
    
    def get_encryptor(self, key_id: str) -> Optional[DataEncryptor]:
        return self._encryptors.get(key_id)
    
    def encrypt_for_storage(
        self,
        data: Union[str, bytes, Dict[str, Any]],
        key_id: Optional[str] = None,
    ) -> Tuple[str, str]:
        if key_id and key_id in self._encryptors:
            encryptor = self._encryptors[key_id]
        else:
            encryptor = self.create_encryptor(key_id=key_id)
            key_id = encryptor.get_key_id()
        
        encrypted_data = encryptor.encrypt(data)
        return json.dumps(encrypted_data.to_dict()), key_id
    
    def decrypt_from_storage(
        self,
        encrypted_json: str,
        key_id: str,
    ) -> Union[str, bytes, Dict[str, Any]]:
        encryptor = self._encryptors.get(key_id)
        if not encryptor:
            raise ValueError(f"Encryptor not found for key_id: {key_id}")
        
        encrypted_dict = json.loads(encrypted_json)
        encrypted_data = EncryptedData.from_dict(encrypted_dict)
        
        return encryptor.decrypt(encrypted_data, as_dict=True)
    
    def rotate_key(self, key_id: str) -> str:
        encryptor = self._encryptors.get(key_id)
        if not encryptor:
            raise ValueError(f"Encryptor not found for key_id: {key_id}")
        
        old_key_id = encryptor.rotate_key()
        self._key_rotation_schedule[key_id] = datetime.now()
        
        return old_key_id
    
    def get_key_info(self, key_id: str) -> Optional[Dict[str, Any]]:
        encryptor = self._encryptors.get(key_id)
        if not encryptor:
            return None
        
        last_rotation = self._key_rotation_schedule.get(key_id)
        
        return {
            "key_id": key_id,
            "algorithm": encryptor.algorithm.value,
            "created_at": last_rotation.isoformat() if last_rotation else None,
            "needs_rotation": self._needs_rotation(key_id),
        }
    
    def _needs_rotation(self, key_id: str) -> bool:
        last_rotation = self._key_rotation_schedule.get(key_id)
        if not last_rotation:
            return True
        
        rotation_period = timedelta(days=90)
        return datetime.now() - last_rotation > rotation_period


class HashManager:
    
    def __init__(self, default_algorithm: HashAlgorithm = HashAlgorithm.SHA_256):
        self._default_algorithm = default_algorithm
    
    def hash(
        self,
        data: str,
        algorithm: Optional[HashAlgorithm] = None,
        salt: Optional[str] = None,
        generate_salt: bool = False,
    ) -> HashResult:
        algorithm = algorithm or self._default_algorithm
        
        if generate_salt and salt is None:
            salt = secrets.token_hex(16)
        
        data_to_hash = data + (salt or "")
        hash_value = hashlib.new(algorithm.value.replace("-", "").lower(), data_to_hash.encode()).hexdigest()
        
        return HashResult(
            hash_value=hash_value,
            algorithm=algorithm.value,
            salt=salt,
        )
    
    def hash_file(
        self,
        file_path: str,
        algorithm: Optional[HashAlgorithm] = None,
        block_size: int = 8192,
    ) -> HashResult:
        algorithm = algorithm or self._default_algorithm
        hash_obj = hashlib.new(algorithm.value.replace("-", "").lower())
        
        with open(file_path, "rb") as f:
            while True:
                block = f.read(block_size)
                if not block:
                    break
                hash_obj.update(block)
        
        return HashResult(
            hash_value=hash_obj.hexdigest(),
            algorithm=algorithm.value,
        )
    
    def verify_hash(
        self,
        data: str,
        expected_hash: str,
        algorithm: Optional[HashAlgorithm] = None,
        salt: Optional[str] = None,
    ) -> bool:
        algorithm = algorithm or self._default_algorithm
        
        data_to_hash = data + (salt or "")
        computed_hash = hashlib.new(
            algorithm.value.replace("-", "").lower(),
            data_to_hash.encode()
        ).hexdigest()
        
        return computed_hash == expected_hash
    
    def hmac(
        self,
        data: str,
        key: str,
        algorithm: Optional[HashAlgorithm] = None,
    ) -> HashResult:
        algorithm = algorithm or self._default_algorithm
        
        import hmac
        hash_obj = hmac.new(
            key.encode(),
            data.encode(),
            algorithm.value.replace("-", "").lower()
        )
        
        return HashResult(
            hash_value=hash_obj.hexdigest(),
            algorithm=algorithm.value,
        )
    
    def pbkdf2_hash(
        self,
        password: str,
        salt: Optional[str] = None,
        iterations: int = 100000,
        algorithm: Optional[HashAlgorithm] = None,
    ) -> HashResult:
        algorithm = algorithm or self._default_algorithm
        
        if salt is None:
            salt = secrets.token_hex(32)
        
        dk = hashlib.pbkdf2_hmac(
            algorithm.value.replace("-", "").lower(),
            password.encode(),
            salt.encode(),
            iterations
        )
        
        return HashResult(
            hash_value=dk.hex(),
            algorithm=algorithm.value,
            salt=salt,
        )
    
    def generate_salt(self, length: int = 16) -> str:
        return secrets.token_hex(length)
