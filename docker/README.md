# creek in a container

**Not tested.** The Dockerfile has never been built or run: the machine it was written on has neither
docker nor podman. It does by hand what `scripts/test_release_install.sh` does and tests: unpack the
release tarball, create its conda environment, run `try.sh`.

It builds from the prebuilt tarball and compiles nothing. Put the tarball next to the Dockerfile:

```bash
cd docker
curl -LO <release-url>/creek-0.1.0-linux-x86_64.tar.gz
docker build -t creek .
```

Running it needs an NVIDIA GPU of sm_70 or newer, its driver, and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/) on the host.

```bash
docker run -it --rm --gpus all creek                     # try.sh: a sample graph, then psql
docker run -i --rm --gpus all creek < ../pg/cookbook.sql # the cookbook statements
docker run -it --rm --gpus all -e CREEK_GPU_MB=2048 creek
```

The image is about 6 GB, most of it RAPIDS and the CUDA libraries cuGraph needs. The server and its
data live in a temporary directory inside the container and are gone when `psql` exits.
`cookbook.sql` is in the image as well: `docker run --rm --gpus all creek sh -c './try.sh < cookbook.sql'`.
