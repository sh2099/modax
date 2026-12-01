#!/bin/bash
# Build the modax CPU-target environment on x86-64 Linux with glibc < 2.38 (Ubuntu 24.04 userland via bwrap).
set -euo pipefail
umask 077
ROOT=${1:-/tmp/sh2099-cpu07}
UV_VERSION=0.13.8
UV_SHA256=61fb26dabc4f0cf1d050fc6c67d40e43e4fae2994af21ebc1e050b233bf2b5ed
UBUNTU_TARBALL=ubuntu-base-24.04.5-base-amd64.tar.gz
UBUNTU_URL=https://cdimage.ubuntu.com/ubuntu-base/releases/24.04/release/$UBUNTU_TARBALL
UBUNTU_SHA256=e77b6f10c2590cef872b33ee9f635a0e3fd1f57fb074c0e52b5c7f56147a0c86
R=$ROOT/rootfs-u2404
T0=$(date +%s)
log() { printf '[%s +%4ds] %s\n' "$(date +%H:%M:%S)" $(( $(date +%s) - T0 )) "$*"; }

mkdir -p "$ROOT" && chmod 700 "$ROOT"
mkdir -p "$ROOT"/{bin,home,logs,tmp,out,cache/uv,cache/uv-python,cache/numba}
df -h /tmp | tail -1

# 1. Ubuntu 24.04 base rootfs
if [ ! -x "$R/usr/bin/apt-get" ]; then
  log "rootfs: downloading"
  rm -rf "$R" && mkdir -p "$R"
  curl -fsSL -o "$ROOT/tmp/$UBUNTU_TARBALL" "$UBUNTU_URL"
  echo "$UBUNTU_SHA256  $ROOT/tmp/$UBUNTU_TARBALL" | sha256sum -c --quiet
  tar -xzf "$ROOT/tmp/$UBUNTU_TARBALL" -C "$R" --exclude='dev/*' 2>/dev/null || true
  rm -f "$ROOT/tmp/$UBUNTU_TARBALL"
  [ -x "$R/usr/bin/apt-get" ] || { echo "rootfs extraction failed" >&2; exit 1; }
  mkdir -p "$R/tmp"
fi

# 2. g++ and make in the rootfs (apt as fake root in a user namespace)
if [ ! -x "$R/usr/bin/g++" ] || [ ! -x "$R/usr/bin/make" ]; then
  log "apt-get install g++ make"
  bwrap --bind "$R" / --dev /dev --proc /proc --tmpfs /tmp \
        --ro-bind /etc/resolv.conf /etc/resolv.conf --ro-bind /etc/hosts /etc/hosts \
        --unshare-user --uid 0 --gid 0 --unshare-ipc --unshare-uts --die-with-parent \
        --setenv HOME /root --setenv DEBIAN_FRONTEND noninteractive \
        --setenv PATH /usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
        bash -c 'set -e
          A="-o APT::Sandbox::User=root"
          apt-get $A update -qq
          apt-get $A install -y -qq --no-install-recommends g++ make >/dev/null
          apt-get $A clean
          rm -rf /var/lib/apt/lists/*
          g++ --version | head -1; make --version | head -1'
fi

# 4. uv (static musl build)
if [ ! -x "$ROOT/bin/uv" ]; then
  log "uv: downloading $UV_VERSION"
  f=$ROOT/tmp/uv.tar.gz
  curl -fsSL -o "$f" "https://github.com/astral-sh/uv/releases/download/$UV_VERSION/uv-x86_64-unknown-linux-musl.tar.gz"
  echo "$UV_SHA256  $f" | sha256sum -c --quiet
  tar -xzf "$f" -C "$ROOT/bin" --strip-components=1 && rm -f "$f"
fi

# 5. sandbox wrapper (no NVIDIA binds)
cat > "$ROOT/bin/u2404" <<EOF
#!/bin/bash
# Ubuntu 24.04 userland (glibc 2.39) on an older host, so manylinux_2_38 wheels load. CPU only.
T=$ROOT
R=\$T/rootfs-u2404
exec bwrap --bind "\$R" / --dev /dev --proc /proc --tmpfs /tmp \\
      --bind "\$T" "\$T" \\
      --ro-bind /etc/resolv.conf /etc/resolv.conf --ro-bind /etc/hosts /etc/hosts \\
      --ro-bind /etc/ssl /etc/host-ssl \\
      --unshare-user --unshare-ipc --unshare-uts --die-with-parent \\
      --setenv HOME "\$T/home" \\
      --setenv PATH "\$T/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" \\
      --setenv UV_CACHE_DIR "\$T/cache/uv" --setenv UV_PYTHON_INSTALL_DIR "\$T/cache/uv-python" \\
      --setenv UV_PYTHON_PREFERENCE only-managed \\
      --setenv XDG_CACHE_HOME "\$T/cache" --setenv NUMBA_CACHE_DIR "\$T/cache/numba" \\
      --setenv TMPDIR "\$T/tmp" \\
      --setenv CUDA_VISIBLE_DEVICES "" --setenv MODAX_TARGET cpu \\
      "\$@"
EOF
chmod 700 "$ROOT/bin/u2404"
U=$ROOT/bin/u2404

# clones
cd "$ROOT"
[ -d modax-0.7 ]     || git clone -q -b cpu-target-0.7 https://github.com/sh2099/modax.git modax-0.7
[ -d DISCO-EB-2.5 ]  || git clone -q -b v2.5.0 https://github.com/cosmo-sims/DISCO-EB.git DISCO-EB-2.5
[ -d DISCO-CMB-0.2 ] || git clone -q -b v0.2.1 https://github.com/cosmo-sims/DISCO-CMB.git DISCO-CMB-0.2
for d in modax-0.7 DISCO-EB-2.5 DISCO-CMB-0.2; do echo "$d $(git -C $d rev-parse --short HEAD) $(git -C $d describe --tags --always)"; done

# venv
log "venv"
nice -n 10 "$U" bash -c "set -e; cd '$ROOT'
  [ -x venv/bin/python ] || uv venv --python 3.12 venv
  uv pip install --python venv/bin/python --no-config \
    numba==0.61.2 llvmlite==0.44.0 numpy==2.2.6 jax==0.10.2 jaxlib==0.10.2 \
    scipy==1.18.0 networkx==3.6.1 cvxopt==1.3.3 classy==3.4.2.0 \
    pytest==9.1.1 pytest-benchmark==5.2.3 pytest-regressions==2.11.0
  uv pip install --python venv/bin/python --no-config --no-deps numba-enzyme-cuda==0.3.1
  uv pip list --python venv/bin/python > logs/pip_list.txt"
log "done. du: $(du -sh "$ROOT" | cut -f1)"
df -h /tmp | tail -1
