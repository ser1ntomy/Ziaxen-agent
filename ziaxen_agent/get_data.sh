#!/bin/sh
# Real public data. Check licences before any company use (HCRL: non-commercial research).
mkdir -p data && cd data
git clone --depth 1 https://github.com/commaai/comma2k19
git clone --depth 1 https://github.com/hani-ravindra/SDV-Cybersecurity-IDS   # third-party HCRL-derived subset
