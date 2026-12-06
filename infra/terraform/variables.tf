variable "aws_region" {
  description = "AWS region for the MedSLM serving stack."
  type        = string
}

variable "project" {
  description = "Project name used for resource names and tags."
  type        = string
  default     = "medslm-foundry"
}

variable "environment" {
  description = "Deployment environment."
  type        = string
  default     = "production"
}

variable "vpc_id" {
  description = "Existing VPC ID."
  type        = string
}

variable "public_subnet_ids" {
  description = "Public subnet IDs for the application load balancer."
  type        = list(string)
}

variable "private_subnet_ids" {
  description = "Private subnet IDs for ECS tasks."
  type        = list(string)
}

variable "container_image" {
  description = "Immutable container image URI for the API."
  type        = string
}

variable "certificate_arn" {
  description = "ACM certificate ARN for HTTPS termination."
  type        = string
}

variable "desired_count" {
  description = "Desired ECS task count."
  type        = number
  default     = 2
}

variable "api_keys_json" {
  description = "Initial tenant API-key JSON. Prefer external secret rotation after bootstrap."
  type        = string
  sensitive   = true
}

variable "model_provider" {
  description = "Generation backend: mock, transformers_local, or vllm."
  type        = string
  default     = "vllm"
}

variable "model_id" {
  description = "Model identifier to serve."
  type        = string
}

variable "redis_url" {
  description = "Redis URL used for distributed rate limiting."
  type        = string
  sensitive   = true
  default     = ""
}

variable "vllm_base_url" {
  description = "Internal or private endpoint for the OpenAI-compatible vLLM service."
  type        = string
  default     = ""
}

variable "provider_api_key" {
  description = "Optional API key for the configured OpenAI-compatible provider endpoint."
  type        = string
  sensitive   = true
  default     = ""
}
