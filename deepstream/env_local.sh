B=${SAM3_DS_HOME:-$HOME/.dev/deepstream}
export DS_ROOT=$B/opt/nvidia/deepstream/deepstream-9.2
export LIBV4L2_PLUGIN_DIR=$DS_ROOT/lib/libv4l/plugins
export LD_LIBRARY_PATH=$B/shim:$DS_ROOT/lib:/usr/local/cuda/lib64:$(.venv/bin/python -c "import sysconfig;print(sysconfig.get_config_var('LIBDIR'))" 2>/dev/null)
export GST_PLUGIN_PATH=$DS_ROOT/lib/gst-plugins GST_REGISTRY=$B/gst-registry.bin
export DS_NVBUF_MEMTYPE=1
