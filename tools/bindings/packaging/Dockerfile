# GPU image of creekdb, from the deb. NOT YET BUILT OR RUN: there was no docker on the machine it was
# written on (features/status/api.tsv, AP-19).
#
#   tools/bindings/packaging/stage.sh build/release /tmp/stage
#   tools/bindings/packaging/build_deb.sh /tmp/stage /tmp/deb
#   docker build -f tools/bindings/packaging/Dockerfile -t creekdb /tmp/deb
#   docker run --rm --gpus all -v "$PWD/db:/data" creekdb -c "RETURN 1" /data
#
# The NVIDIA Container Toolkit (--gpus) mounts the host's libcuda.so.1 and device files into the
# container; the image has no driver of its own.
FROM ubuntu:24.04

ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility

COPY creekdb_*_amd64.deb /tmp/
RUN apt-get update \
    && apt-get install -y --no-install-recommends /tmp/creekdb_*_amd64.deb \
    && rm -f /tmp/creekdb_*_amd64.deb \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /data
ENTRYPOINT ["/usr/bin/creekdb"]
