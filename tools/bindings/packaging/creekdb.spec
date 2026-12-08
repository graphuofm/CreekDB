# Packages a stage made by stage.sh. See build_rpm.sh.
%define debug_package %{nil}
# The bundled libraries stay as they are: no stripping, no generated dependencies on their SONAMEs.
%global __os_install_post %{nil}
%global _build_id_links none
%global _binary_payload w3T0.xzdio
AutoReqProv: no

Name:           creekdb
Version:        %{creekdb_version}
Release:        1
Summary:        GPU graph database
License:        Apache-2.0
ExclusiveArch:  x86_64
Requires:       glibc >= 2.28

%description
creekdb runs Cypher queries on an NVIDIA GPU (sm_70 or newer). Contains the creekdb command-line
client, the library with its C and C++ headers under /opt/creekdb, and the libcudf, libcugraph and CUDA
libraries it needs. The NVIDIA driver, which provides libcuda.so.1, must be installed separately.

%install
mkdir -p %{buildroot}
cp -al %{creekdb_stage}/. %{buildroot}/

%files
/opt/creekdb
/usr/bin/creekdb
