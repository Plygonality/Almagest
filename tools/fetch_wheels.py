"""Download the pinned wheels into almagest/wheels and check their SHA-256."""

import hashlib
import urllib.request
from pathlib import Path

HOST = "https://files.pythonhosted.org/packages/"
WHEELS = {
    "67/f4/8bf2d9d66da3f5fb15e8f1df588dbcd981932e99b3681b95222b177ae03a/astropy-8.0.3-cp311-abi3-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl":
        "9ca5ea49d7146fdbf53bb9052a01362f33314a102d8af412874c14e935a7e9ee",
    "c2/fc/26f9dfcb57dc294c387727b6573ffa1e0ada641011b457adea1dfc66f47b/astropy-8.0.3-cp311-abi3-win_amd64.whl":
        "a33f191dca8c6ecc1ab99f5dba4a30bdedefbb80cdcfe2414cb1fd8c12e9ef86",
    "e4/6f/f86cfcd98aae05d87d5acb9f9f14a575e9b508309fa905ebd3c885749c7c/astropy-8.0.3-cp311-abi3-macosx_11_0_arm64.whl":
        "2aa1a29991f9c76dd5a337a2448b06a9e8c8e2be9c61bafafa3c1e2bad0130ae",
    "e5/e0/050018d855d26d3c0b4a7d1b2ed692be758ce276d8289e2a2b44ba1014a5/pyerfa-2.0.1.5-cp39-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl":
        "0e43c7194e3242083f2350b46c09fd4bf8ba1bcc0ebd1460b98fc47fe2389906",
    "b4/11/97233cf23ad5411ac6f13b1d6ee3888f90ace4f974d9bf9db887aa428912/pyerfa-2.0.1.5-cp39-abi3-win_amd64.whl":
        "66292d437dcf75925b694977aa06eb697126e7b86553e620371ed3e48b5e0ad0",
    "11/4a/31a363370478b63c6289a34743f2ba2d3ae1bd8223e004d18ab28fb92385/pyerfa-2.0.1.5-cp39-abi3-macosx_11_0_arm64.whl":
        "be1aeb70390dd03a34faf96749d5cabc58437410b4aab7213c512323932427df",
    "6d/02/123fb71a562339d0d384f474ebd0020cf4abb4520716ba5e68b52aa69a43/pyyaml-6.0.5-cp313-cp313-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl":
        "7ff4001d34d9ff63ad938638843db68848258d6c7f5d3590b2fd95ace847002e",
    "03/5e/5d53fea63184b75c8feac06df4c6ac13b63df5210fbcd1dbc73a99e4e726/pyyaml-6.0.5-cp313-cp313-win_amd64.whl":
        "3070a496f8da53a60a49c809704bb9114f12ddada9eac7c5adabf7b41dd62230",
    "8b/87/1a880870af3b20046734a240d26cef63c8233c4decbed3cdcc8d04314004/pyyaml-6.0.5-cp313-cp313-macosx_11_0_arm64.whl":
        "a4b16f83777eef76db37cc56ff6a00db7a9fd140e3b3eac8e3c10ba8bde7fe9b",
    "42/db/8e06673659e5906ce3ee9b04d252a6f71615d0a972898ed9ffcb39782ee8/astropy_iers_data-0.2026.12.28.0.32.20-py3-none-any.whl":
        "99eb69997d51dd81ec8667bc5645037ea9774cba26fa8d17a7fbcacbdb3f3857",
}


def main():
    folder = Path(__file__).resolve().parents[1] / "almagest" / "wheels"
    folder.mkdir(exist_ok=True)
    digest = lambda data: hashlib.sha256(data).hexdigest()
    for path, expected in WHEELS.items():
        target = folder / path.rsplit("/", 1)[1]
        if target.exists() and digest(target.read_bytes()) == expected:
            continue
        data = urllib.request.urlopen(HOST + path, timeout=120).read()
        if digest(data) != expected:
            raise SystemExit(f"Wrong SHA-256: {target.name}")
        target.write_bytes(data)
        print("fetched", target.name)


if __name__ == "__main__":
    main()
