#!/bin/sh
# ns-3 3.44 from the Python package index (pip install ns3); builds stations_ns3 beside this file
P=$(python3 -c "import ns3; print(list(ns3.__path__)[0])"); cd "$(dirname "$0")"
g++ -std=c++20 -O2 -I$P/include stations_ns3.cc -o stations_ns3 -L$P/lib64 -lns3.44-core -lns3.44-spectrum -lns3.44-mobility -lns3.44-propagation -lns3.44-network -Wl,-rpath,$P/lib64 -Wl,--allow-shlib-undefined
