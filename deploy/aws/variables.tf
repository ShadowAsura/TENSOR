variable "region" {
  description = "AWS region for the whole cluster."
  type        = string
  default     = "us-west-2"
}

variable "operator_cidr" {
  description = <<-EOT
    Your public IP as a CIDR, for example "203.0.113.7/32". Only this address can
    reach SSH (22) and the nodes' HTTP API (8000) from outside the cluster. The
    nodes have no authentication, so never use 0.0.0.0/0.
  EOT
  type        = string

  validation {
    condition     = var.operator_cidr != "0.0.0.0/0"
    error_message = "The node API has no authentication; restrict it to your own address."
  }
}

variable "ssh_public_key_path" {
  description = "Public key installed on every VM (the matching private key is used with --key)."
  type        = string
  default     = "~/.ssh/id_ed25519.pub"
}

variable "l40_nodes" {
  description = "Nodes that declare 2 L40 GPUs (48 GB each), like the simulated cluster."
  type        = number
  default     = 6
}

variable "a100_nodes" {
  description = "Nodes that declare 2 A100 GPUs (80 GB each)."
  type        = number
  default     = 6
}

variable "instance_type" {
  description = <<-EOT
    VM type. Jobs are simulated, so the nodes only need CPU and a little memory;
    the declared GPUs are part of the cluster config, not the hardware. Mind the
    account's vCPU quota: new accounts often allow about 32 vCPUs, which is 16 of
    these 2-vCPU VMs.
  EOT
  type        = string
  default     = "t3.small"
}

variable "forward_hold" {
  description = "Seconds a node holds a job it cannot place before forwarding it (see experiments/README.md)."
  type        = number
  default     = 0.1
}

variable "name" {
  description = "Prefix for resource names and tags."
  type        = string
  default     = "torch"
}
