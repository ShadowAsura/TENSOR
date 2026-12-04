output "ecr_repository_url" {
  value = aws_ecr_repository.tensor.repository_url
}

output "cluster_file" {
  description = "Config for deploy.cloud and deploy.demo --backend ssh."
  value       = local_file.cluster.filename
}

output "node_public_ips" {
  value = { for id, i in aws_instance.node : id => i.public_ip }
}

output "next_steps" {
  value = <<-EOT
    1. ./push-image.sh                        (build and push the node image to ECR)
    2. python -m deploy.cloud --config ${local_file.cluster.filename} --key <private key> launch --design gossip
    3. python -m deploy.demo --backend ssh --ssh-key <private key> --cluster ${local_file.cluster.filename} --design gossip --execution-scale 1 --results results.json
    4. terraform destroy                      (stops all charges)
  EOT
}
