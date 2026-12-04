# Sourced by up.sh and down.sh, from deploy/aws.

key=${TENSOR_SSH_KEY:-$HOME/.ssh/tensor_aws}

# Terraform cannot read every kind of AWS CLI login, so hand it the CLI's
# current credentials.
if [ -z "${AWS_ACCESS_KEY_ID:-}" ] && credentials=$(aws configure export-credentials --format env 2>/dev/null); then
  eval "$credentials"
fi

# Later settings win: run.tfvars can override the detected address.
terraform_vars=()
if ! grep -qs '^[[:space:]]*operator_cidr' out/run.tfvars; then
  address=$(curl -fsS -m 10 https://checkip.amazonaws.com)
  terraform_vars+=(-var "operator_cidr=$address/32")
fi
if [ -f out/run.tfvars ]; then
  terraform_vars+=(-var-file=out/run.tfvars)
fi
terraform_vars+=(-var "ssh_public_key_path=$key.pub")
