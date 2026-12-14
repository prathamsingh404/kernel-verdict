# Source this file only for the isolated /opt/kernelverdict installation.
source /opt/kernelverdict/bin/activate
export CUDA_HOME="$VIRTUAL_ENV/usr/local/cuda-12.8"
export PATH="$CUDA_HOME/bin:$PATH"
export CPATH="$VIRTUAL_ENV/usr/include/python3.12:$VIRTUAL_ENV/usr/include"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
