#!/bin/bash
# Destroy the AWS cluster that up.sh created, with the image repository.
#
#   deploy/aws/down.sh [terraform destroy options]
#
# Reads the same out/run.tfvars as up.sh. Terraform asks before destroying. The
# SSH key, tokens and settings are kept for the next up.sh.
set -euo pipefail
cd "$(dirname "$0")"
. ./common.sh

terraform destroy "${terraform_vars[@]}" "$@"
