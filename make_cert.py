"""Create a self-signed certificate so a phone can use the camera over HTTPS."""
import datetime
import ipaddress
import os
import socket

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID

HERE = os.path.dirname(os.path.abspath(__file__))
KEY = os.path.join(HERE, "key.pem")
CERT = os.path.join(HERE, "cert.pem")

key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "spotwatch-local")])
alt = [x509.DNSName("localhost"), x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]
try:
    lan_ip = socket.gethostbyname(socket.gethostname())
    if lan_ip != "127.0.0.1":
        alt.append(x509.IPAddress(ipaddress.ip_address(lan_ip)))
except Exception:
    pass

cert = (
    x509.CertificateBuilder()
    .subject_name(name)
    .issuer_name(name)
    .public_key(key.public_key())
    .serial_number(x509.random_serial_number())
    .not_valid_before(datetime.datetime.now(datetime.UTC) - datetime.timedelta(days=1))
    .not_valid_after(datetime.datetime.now(datetime.UTC) + datetime.timedelta(days=3650))
    .add_extension(x509.SubjectAlternativeName(alt), critical=False)
    .sign(key, hashes.SHA256())
)
with open(KEY, "wb") as f:
    f.write(key.private_bytes(serialization.Encoding.PEM,
                              serialization.PrivateFormat.TraditionalOpenSSL,
                              serialization.NoEncryption()))
with open(CERT, "wb") as f:
    f.write(cert.public_bytes(serialization.Encoding.PEM))
print("Created key.pem and cert.pem")
print("Open https://<this-computer-IP>:8443/camera on your phone and accept the warning.")
