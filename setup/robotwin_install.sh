#!/usr/bin/env bash
set -e

# OIDN download/extraction cache, usually the ReOPD setup/ directory.
if [[ -z "${REPAIR_ROOT:-}" ]]; then
    echo "Set REPAIR_ROOT (OIDN cache directory, e.g. /path/to/ReOPD/setup)." >&2
    exit 2
fi

# SAPIEN bundles OIDN 2.0.1; Blackwell needs >=2.3.3. Pin 2.3.3 here.
install_oidn() {
    REPAIR_ROOT="${REPAIR_ROOT}" "${ROBOTWIN_PYTHON:-python}" - <<'OIDN_PY'
import importlib.util
import json
from pathlib import Path
import os
import shutil
import subprocess
import sys
import urllib.request

VERSION = "2.3.3"
URL = f"https://github.com/RenderKit/oidn/releases/download/v{VERSION}/oidn-{VERSION}.x86_64.linux.tar.gz"

def install():
    work_dir = Path(os.environ["REPAIR_ROOT"]) / "oidn"
    spec = importlib.util.find_spec("sapien")
    if spec is None:
        raise RuntimeError("SAPIEN must be installed in this Python environment first")
    package = Path(spec.origin).parent
    loader = package / "_oidn_tricks.py"
    bundle = package / "oidn_library"
    backup = package / "oidn_before_2_3_3"
    required = [bundle / f"libOpenImageDenoise{suffix}.so.{VERSION}"
                for suffix in ("", "_core", "_device_cuda")]
    if all(path.is_file() for path in required) and VERSION in loader.read_text():
        print(f"SAPIEN already uses OIDN {VERSION}")
        return
    work_dir.mkdir(parents=True, exist_ok=True)
    archive = work_dir / f"oidn-{VERSION}.x86_64.linux.tar.gz"
    if not archive.exists():
        print(f"Downloading {URL}", flush=True)
        # Buffer the download before writing to NAS; urlretrieve's 8-KiB writes
        # make this shared filesystem unnecessarily slow. Never cache partial files.
        with urllib.request.urlopen(URL, timeout=60) as response:
            content = response.read()
            if response.headers.get("Content-Length") and len(content) != int(response.headers["Content-Length"]):
                raise RuntimeError("Incomplete OIDN download")
        partial = archive.with_suffix(".partial")
        partial.write_bytes(content)
        partial.replace(archive)
    subprocess.run(["tar", "-xzf", str(archive), "-C", str(work_dir)], check=True)
    source = work_dir / f"oidn-{VERSION}.x86_64.linux" / "lib"
    if not (source / f"libOpenImageDenoise_device_cuda.so.{VERSION}").is_file():
        raise RuntimeError("Downloaded bundle has no CUDA device plugin")
    if not backup.exists():
        backup.mkdir()
        shutil.copytree(bundle, backup / "oidn_library", symlinks=True)
        shutil.copy2(loader, backup / "_oidn_tricks.py")
    shutil.rmtree(bundle)
    shutil.copytree(source, bundle, symlinks=True)
    # Preload the matching SONAME before libsvulkan2 resolves its dependency.
    loader.write_text('''import ctypes
from pathlib import Path

_library = Path(__file__).parent / "oidn_library"
ctypes.CDLL(str(_library / "libOpenImageDenoise_core.so.2.3.3"), ctypes.RTLD_GLOBAL)
oidn_dll = ctypes.CDLL(str(_library / "libOpenImageDenoise.so.2"), ctypes.RTLD_GLOBAL)
''')
    (work_dir / "installation.json").write_text(json.dumps({
        "python": sys.executable, "sapien_package": str(package),
        "oidn_version": VERSION, "source": URL, "rollback": str(backup),
    }, indent=2) + "\n")
    print(f"Installed OIDN {VERSION} into {bundle}; validate rendering before evaluation.")

install()
OIDN_PY
}

if [[ "${1:-}" == "--oidn-only" ]]; then
    install_oidn
    exit 0
fi

export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-9.0}"

echo "Installing the necessary packages ..."
pip install -r script/requirements.txt
install_oidn

echo "Installing pytorch3d ..."
cd envs
git clone https://github.com/facebookresearch/pytorch3d
cd pytorch3d
pip install -e . --no-build-isolation
cd ../..
# pip install "git+https://github.com/facebookresearch/pytorch3d.git@stable" --no-build-isolation

echo "Adjusting code in sapien/wrapper/urdf_loader.py ..."
# location of sapien, like "~/.conda/envs/RoboTwin/lib/python3.10/site-packages/sapien"
SAPIEN_LOCATION=$(pip show sapien | grep 'Location' | awk '{print $2}')/sapien
# Adjust some code in wrapper/urdf_loader.py
URDF_LOADER=$SAPIEN_LOCATION/wrapper/urdf_loader.py
# ----------- before -----------
# 667         with open(urdf_file, "r") as f:
# 668             urdf_string = f.read()
# 669 
# 670         if srdf_file is None:
# 671             srdf_file = urdf_file[:-4] + "srdf"
# 672         if os.path.isfile(srdf_file):
# 673             with open(srdf_file, "r") as f:
# 674                 self.ignore_pairs = self.parse_srdf(f.read())
# ----------- after  -----------
# 667         with open(urdf_file, "r", encoding="utf-8") as f:
# 668             urdf_string = f.read()
# 669 
# 670         if srdf_file is None:
# 671             srdf_file = urdf_file[:-4] + ".srdf"
# 672         if os.path.isfile(srdf_file):
# 673             with open(srdf_file, "r", encoding="utf-8") as f:
# 674                 self.ignore_pairs = self.parse_srdf(f.read())
sed -i -E 's/("r")(\))( as)/\1, encoding="utf-8") as/g' $URDF_LOADER


echo "Adjusting code in mplib/planner.py ..."
# location of mplib, like "~/.conda/envs/RoboTwin/lib/python3.10/site-packages/mplib"
MPLIB_LOCATION=$(pip show mplib | grep 'Location' | awk '{print $2}')/mplib

# Adjust some code in planner.py
# ----------- before -----------
# 807             if np.linalg.norm(delta_twist) < 1e-4 or collide or not within_joint_limit:
# 808                 return {"status": "screw plan failed"}
# ----------- after  ----------- 
# 807             if np.linalg.norm(delta_twist) < 1e-4 or not within_joint_limit:
# 808                 return {"status": "screw plan failed"}
PLANNER=$MPLIB_LOCATION/planner.py
sed -i -E 's/(if np.linalg.norm\(delta_twist\) < 1e-4 )(or collide )(or not within_joint_limit:)/\1\3/g' $PLANNER

echo "Installing Curobo ..."
cd envs
git clone https://github.com/NVlabs/curobo.git
cd curobo
pip install -e . --no-build-isolation
cd ../..

echo "Installation basic environment complete!"
echo -e "You need to:"
echo -e "    1. \033[34m\033[1m(Important!)\033[0m Download assets from huggingface."
echo -e "    2. Install requirements for running baselines. (Optional)"
echo "See INSTALLATION.md for more instructions."
