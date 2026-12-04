# A TENSOR cluster on EC2. Jobs are simulated, so the VMs are small CPU
# instances that declare GPUs in the cluster config. Everything lives in one
# VPC and one availability zone; use `deploy.cloud netem` to add network delay.

locals {
  base = jsondecode(file("${path.module}/${var.cluster_file}"))

  # The workers `tensor-sweep` simulates, as `tensor-tools cluster` lists them.
  workers = jsondecode(file("${path.module}/${var.workers_file}")).workers

  # The coordinator is a VM too, but only the centralized design runs it.
  node_ids = concat([for w in local.workers : w.id], ["coordinator"])

  # Fixed private addresses, so the config is known before the VMs exist.
  private_ips = { for i, id in local.node_ids : id => cidrhost(aws_subnet.cluster.cidr_block, 10 + i) }
  addresses   = { for id, ip in local.private_ips : id => "http://${ip}:8000" }

  # Design options come from var.cluster_file; the hold and the number of
  # cells are set here.
  design_options = {
    for name in ["gossip", "periodic", "sampling", "beehive"] :
    name => merge(
      local.base[name],
      { for k, v in { forward_hold = var.forward_hold } : k => v if name != "beehive" },
      { for k, v in { cells = var.cells } : k => v if try(local.base[name].topology, "") == "cells" },
    )
  }

  cluster = merge(
    { for k, v in local.base : k => v if !contains(["workers", "joiners", "addresses", "published", "gossip", "periodic", "sampling", "beehive"], k) },
    local.design_options,
    { workers = local.workers, addresses = local.addresses },
  )
}

data "aws_ssm_parameter" "al2023" {
  name = "/aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-x86_64"
}

data "aws_availability_zones" "available" {
  state = "available"
}

# --------------------------------------------------------------------------
# Network
# --------------------------------------------------------------------------

resource "aws_vpc" "cluster" {
  cidr_block           = "10.42.0.0/16"
  enable_dns_hostnames = true
  tags                 = { Name = var.name }
}

resource "aws_internet_gateway" "cluster" {
  vpc_id = aws_vpc.cluster.id
  tags   = { Name = var.name }
}

resource "aws_subnet" "cluster" {
  vpc_id                  = aws_vpc.cluster.id
  cidr_block              = "10.42.1.0/24"
  availability_zone       = data.aws_availability_zones.available.names[0]
  map_public_ip_on_launch = true
  tags                    = { Name = var.name }
}

resource "aws_route_table" "cluster" {
  vpc_id = aws_vpc.cluster.id
  route {
    cidr_block = "0.0.0.0/0"
    gateway_id = aws_internet_gateway.cluster.id
  }
  tags = { Name = var.name }
}

resource "aws_route_table_association" "cluster" {
  subnet_id      = aws_subnet.cluster.id
  route_table_id = aws_route_table.cluster.id
}

resource "aws_security_group" "node" {
  name_prefix = "${var.name}-"
  description = "TENSOR nodes: the operator and the cluster itself only"
  vpc_id      = aws_vpc.cluster.id

  ingress {
    description = "ssh from the operator"
    from_port   = 22
    to_port     = 22
    protocol    = "tcp"
    cidr_blocks = [var.operator_cidr]
  }
  ingress {
    description = "node API over HTTPS from the operator and API users"
    from_port   = 8443
    to_port     = 8443
    protocol    = "tcp"
    cidr_blocks = var.public_api ? ["0.0.0.0/0"] : concat([var.operator_cidr], var.api_cidrs)
  }
  # Let's Encrypt validates from addresses it does not publish. The proxy only
  # answers its challenges here; nothing on this port reaches a node.
  ingress {
    description = "certificate validation"
    from_port   = 80
    to_port     = 80
    protocol    = "tcp"
    cidr_blocks = ["0.0.0.0/0"]
  }
  ingress {
    description = "node API between nodes"
    from_port   = 8000
    to_port     = 8000
    protocol    = "tcp"
    self        = true
  }
  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
  tags = { Name = var.name }
}

# --------------------------------------------------------------------------
# Image registry and VM identity
# --------------------------------------------------------------------------

resource "aws_ecr_repository" "tensor" {
  name         = var.name
  force_delete = true # `terraform destroy` removes the images too
}

resource "aws_iam_role" "node" {
  name_prefix = "${var.name}-node-"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Action    = "sts:AssumeRole"
      Principal = { Service = "ec2.amazonaws.com" }
    }]
  })
}

resource "aws_iam_role_policy_attachment" "ecr_read" {
  role       = aws_iam_role.node.name
  policy_arn = "arn:aws:iam::aws:policy/AmazonEC2ContainerRegistryReadOnly"
}

resource "aws_iam_instance_profile" "node" {
  name_prefix = "${var.name}-node-"
  role        = aws_iam_role.node.name
}

resource "aws_key_pair" "operator" {
  key_name_prefix = "${var.name}-"
  public_key      = file(pathexpand(var.ssh_public_key_path))
}

# --------------------------------------------------------------------------
# VMs
# --------------------------------------------------------------------------

resource "aws_instance" "node" {
  for_each = local.private_ips

  ami                    = data.aws_ssm_parameter.al2023.value
  instance_type          = var.instance_type
  subnet_id              = aws_subnet.cluster.id
  private_ip             = each.value
  vpc_security_group_ids = [aws_security_group.node.id]
  iam_instance_profile   = aws_iam_instance_profile.node.name
  key_name               = aws_key_pair.operator.key_name

  user_data = templatefile("${path.module}/user_data.sh.tftpl", {
    cluster_gz_b64 = base64gzip(jsonencode(local.cluster))
    registry       = split("/", aws_ecr_repository.tensor.repository_url)[0]
    image          = "${aws_ecr_repository.tensor.repository_url}:latest"
    region         = var.region
    acme_directory = var.acme_directory
  })
  user_data_replace_on_change = true

  root_block_device {
    volume_size = 16
    volume_type = "gp3"
  }
  metadata_options {
    http_tokens = "required"
  }
  tags = { Name = "${var.name}-${each.key}", Node = each.key }
}

# The file the tools in deploy/ read: the cluster config plus how to reach
# and control each node. It is the only place the public addresses appear.
resource "local_file" "cluster" {
  filename             = "${path.module}/out/cluster.json"
  file_permission      = "0600"
  directory_permission = "0755"
  content = jsonencode(merge(local.cluster, {
    public_api = var.public_api
    image      = "${aws_ecr_repository.tensor.repository_url}:latest"
    published  = { for id, i in aws_instance.node : id => "https://${i.public_ip}:8443" }
    ssh        = { for id, i in aws_instance.node : id => "ec2-user@${i.public_ip}" }
  }))
}
