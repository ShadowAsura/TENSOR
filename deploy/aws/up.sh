#!/bin/bash
# Create or update the AWS cluster, push the node image and launch the nodes.
#
#   deploy/aws/up.sh [deploy.cloud launch options]    (default: --design gossip)
#
# Terraform settings go in deploy/aws/out/run.tfvars (optional), which down.sh
# reads too. operator_cidr defaults to this machine's public IP. The SSH key
# ($TENSOR_SSH_KEY, default ~/.ssh/tensor_aws) and the tokens (out/token and
# out/admin-token, unless TENSOR_AUTH_TOKEN and TENSOR_ADMIN_TOKEN are set) are
# created if missing. Terraform asks before it changes anything.
set -euo pipefail
cd "$(dirname "$0")"
. ./common.sh

mkdir -p out
[ -f "$key" ] || ssh-keygen -q -t ed25519 -N "" -f "$key"

token() { # file: print the token in it, creating one first if needed
  [ -s "$1" ] || (umask 077 && openssl rand -hex 32 >"$1")
  cat "$1"
}
TENSOR_AUTH_TOKEN=${TENSOR_AUTH_TOKEN:-$(token out/token)}
TENSOR_ADMIN_TOKEN=${TENSOR_ADMIN_TOKEN:-$(token out/admin-token)}
export TENSOR_AUTH_TOKEN TENSOR_ADMIN_TOKEN

terraform init -input=false
terraform apply "${terraform_vars[@]}"

# the repository URL is <account>.dkr.ecr.<region>.amazonaws.com/<name>
AWS_REGION=$(terraform output -raw ecr_repository_url | cut -d. -f4) ./push-image.sh

[ $# -gt 0 ] || set -- --design gossip
cd ../..
python3 -m deploy.cloud --config deploy/aws/out/cluster.json --key "$key" launch "$@"

echo
echo "Node URLs are under \"published\" in deploy/aws/out/cluster.json."
echo "Tokens, unless you set your own: deploy/aws/out/token (users) and admin-token."
echo "The cluster costs money until you run deploy/aws/down.sh."
