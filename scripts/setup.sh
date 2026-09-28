apt-get update && apt-get install ffmpeg libsm6 libxext6 g++-11 -y

git config --global user.email ledoye@kaist.ac.kr
git config --global user.name LeeDongYeun

pip install uv
# uv venv
# source .venv/bin/activate
uv pip install -e .

cd hva/kernels
bash setup.sh
cd 3rdparty/flashinfer
cp ../../../../assets/patches/modifications.patch ./
git apply modifications.patch
pip install --no-build-isolation --verbose --editable . # Block Sparse Attention with varied block sizes