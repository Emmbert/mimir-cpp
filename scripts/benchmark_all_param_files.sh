#!/usr/bin/env bash

./run_benchmarks.sh --paramfile ../parameter_files/Mimir-I.json
./run_benchmarks.sh --paramfile ../parameter_files/Mimir-II.json
"./run_benchmarks_c=1.sh" --paramfile ../parameter_files/Mimir-III.json
"./run_benchmarks_c=1.sh" --paramfile ../parameter_files/Mimir-IV.json
"./run_benchmarks_c=1.sh" --paramfile ../parameter_files/Mimir-V.json
./run_benchmarks.sh --paramfile ../parameter_files/Mimir-bge.json
