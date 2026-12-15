set -eu

bridge="$PWD/experiments/cec_bridge.cpp"
mkdir -p "$1"
cd "$1"

fetch() {
    curl --fail --silent --show-error --location "$1" --output "$2"
    printf '%s  %s\n' "$3" "$2" | shasum -a 256 -c -
}

base=https://raw.githubusercontent.com/P-N-Suganthan/2026-CEC/35ca2892c5ba709637394028e92db342fdd36322
fetch "$base/BC-SOP.zip" BC-SOP.zip 66b8449dcb0c0e81fbc092891da50fe52611f2f580ada6d174ece2026308fe72
fetch "$base/Results-Data/SOP_CEC2026.zip" SOP_CEC2026.zip 97138aa77e8e26b0846d678cb782518d4a7beebdf5c400a89f7ef58684292ebd
fetch https://raw.githubusercontent.com/charilog/optimsolution/df6c469c26fea808463ea465c3c4a657ecc71909/datasets/atde_cec2017_runs.csv atde.csv 72bcb44ec3fe3d146834293837239354bdd712cf6fd175d5d86b4178070203f2
fetch https://raw.githubusercontent.com/numbbo/data-archive/gh-pages/data-archive/bbob/2009/BIPOP-CMA-ES_hansen_noiseless.tgz bipop.tgz 6b1276dc15988dc71db0d48525ae8c41781aba8a171079159cdc845cc0f1932d

dir=BC-SOP/RDE26-SOP/rde26-sop/src/evolutionary_computation/problems/cec2017_sop
unzip -oq SOP_CEC2026.zip
unzip -oq BC-SOP.zip "BC-SOP/RDE26-SOP/rde26-sop/src/*"
cxx=${CXX:-c++}
"$cxx" -std=c++17 -O3 -shared -fPIC -I"$dir" "$bridge" -o cec.so
unzip -p BC-SOP.zip BC-SOP/DE_2LS.cpp | sed 's/cec17_test_func.cc"/cec17_test_func.cpp"/;s/bool TimeComplexity = true/bool TimeComplexity = false/' > de2.cpp
"$cxx" -std=c++17 -O3 -I"$dir" -include cstring de2.cpp -o de2
cd BC-SOP/RDE26-SOP/rde26-sop/src/rdex_sandbox
problems=../evolutionary_computation/problems/cec2017_sop
bridge=../evolutionary_computation/optimizers/cpp_bridge
"$cxx" -O3 -std=c++14 rdex_sop_cli.cpp rdex_sop.cpp "$problems/cec17_func.cpp" "$bridge/problem_bridge.cpp" -I. -I"$problems" -I"$bridge" -o rde26
