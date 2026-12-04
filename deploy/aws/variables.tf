variable "region" {
  description = "AWS region for the whole cluster."
  type        = string
  default     = "us-west-2"
}

variable "operator_cidr" {
  description = <<-EOT
    Your public IP as a CIDR, for example "203.0.113.7/32". Only this address can
    reach SSH (22) from outside the cluster, and it can reach the nodes' HTTPS API
    (8443).
  EOT
  type        = string

  validation {
    condition     = var.operator_cidr != "0.0.0.0/0"
    error_message = "SSH and the node API must be restricted to your own address."
  }
}

variable "api_cidrs" {
  description = <<-EOT
    More addresses that may use the nodes' HTTPS API (8443) but not SSH, for
    people who submit jobs without operating the cluster.
  EOT
  type        = list(string)
  default     = []

  validation {
    condition     = !contains(var.api_cidrs, "0.0.0.0/0")
    error_message = "To open the API to everyone, set public_api = true instead."
  }
}

variable "public_api" {
  description = <<-EOT
    Open the HTTPS API (8443) to the whole internet. The tokens are then its only
    protection, and `deploy.cloud launch` requires TENSOR_ADMIN_TOKEN. SSH stays
    restricted to `operator_cidr`.
  EOT
  type        = bool
  default     = false
}

variable "acme_directory" {
  description = <<-EOT
    Where the nodes get their TLS certificates. For repeated test deployments,
    Let's Encrypt's staging directory
    (https://acme-staging-v02.api.letsencrypt.org/directory) has looser rate
    limits, but clients do not trust its certificates.
  EOT
  type        = string
  default     = "https://acme-v02.api.letsencrypt.org/directory"
}

variable "ssh_public_key_path" {
  description = "Public key installed on every VM (the matching private key is used with --key)."
  type        = string
  default     = "~/.ssh/id_ed25519.pub"
}

variable "cluster_file" {
  description = <<-EOT
    Cluster config that supplies the design options, relative to this folder.
    The default runs the peer-to-peer designs in cells; use "../cluster.json"
    for the flat ring. Its workers and addresses are replaced by this
    deployment's.
  EOT
  type        = string
  default     = "../cluster-cells.json"
}

variable "workers_file" {
  description = <<-EOT
    The workers, one VM each, as written by `tensor-tools cluster --nodes N`
    (relative to this folder). The committed file has 31 nodes.
  EOT
  type        = string
  default     = "workers.json"
}

variable "instance_type" {
  description = <<-EOT
    VM type. Jobs are simulated, so the nodes only need CPU and a little memory;
    the declared GPUs are part of the cluster config, not the hardware. Mind the
    account's vCPU quota: new accounts often allow about 32 vCPUs, and the
    default 32 VMs of this 1-vCPU type use all 32.
  EOT
  type        = string
  default     = "t2.small"
}

variable "cells" {
  description = <<-EOT
    The number of cells, for designs that cluster_file runs in cells. It
    replaces the file's own count, which suits the six-node Docker demo. The
    default gives the 31 workers cells of about 8, the sweeps' default size.
  EOT
  type        = number
  default     = 4
}

variable "forward_hold" {
  description = "Seconds a node holds a job it cannot place before forwarding it (see experiments/README.md)."
  type        = number
  default     = 0.1
}

variable "name" {
  description = "Prefix for resource names and tags."
  type        = string
  default     = "tensor"
}
