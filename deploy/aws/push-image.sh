#!/bin/bash
# Build the node image and push it to this deployment's ECR repository.
# Run from anywhere after `terraform apply`; needs docker and the aws CLI.
set -euo pipefail
cd "$(dirname "$0")"
repo=$(terraform output -raw ecr_repository_url)
region=${AWS_REGION:-$(terraform console <<<'var.region' | tr -d '"')}
aws ecr get-login-password --region "$region" | docker login --username AWS --password-stdin "${repo%%/*}"
docker build -f ../Dockerfile -t "$repo:latest" ../..
docker push "$repo:latest"
