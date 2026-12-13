# NEVER BUILT OR RUN: the machine this was written on has neither docker nor podman. It was checked by
# reading only; see docker/README.md.
#
# An image with creek and PostgreSQL 18 from the prebuilt release tarball (docs/install.md); nothing is
# compiled. Its default command is the try-out: a private server with a sample graph, then psql.
#
#   curl -LO <release-url>/creek-0.1.0-linux-x86_64.tar.gz      # next to this file
#   docker build -t creek docker/
#   docker run -it --rm --gpus all creek                         # needs the NVIDIA Container Toolkit
#   docker run -i --rm --gpus all creek < pg/cookbook.sql        # the cookbook, without a terminal
FROM condaforge/miniforge3:latest

ARG CREEK_TARBALL=creek-0.1.0-linux-x86_64.tar.gz

# The NVIDIA Container Toolkit mounts the GPU and the driver's libraries (libcuda) only when these are
# set; NVIDIA's own base images set them, this one does not.
ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

COPY ${CREEK_TARBALL} /tmp/creek.tar.gz
RUN tar -C /opt -xzf /tmp/creek.tar.gz \
    && mv /opt/creek-*-linux-x86_64 /opt/creek \
    && rm /tmp/creek.tar.gz \
    && conda env create -q -y -p /opt/creek-env -f /opt/creek/environment.yml \
    && conda clean -a -y

# PostgreSQL does not run as root.
RUN useradd --create-home creek
USER creek
WORKDIR /opt/creek
ENV PATH=/opt/creek-env/bin:$PATH

CMD ["./try.sh"]
