output "alb_dns_name" {
  description = "Public DNS name of the MedSLM application load balancer."
  value       = aws_lb.api.dns_name
}

output "ecr_repository_url" {
  description = "ECR repository URL for MedSLM images."
  value       = aws_ecr_repository.api.repository_url
}

output "ecs_service_name" {
  description = "ECS service name."
  value       = aws_ecs_service.api.name
}

output "secret_arn" {
  description = "Secrets Manager ARN containing application secrets."
  value       = aws_secretsmanager_secret.app.arn
  sensitive   = true
}
