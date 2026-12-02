# Deployment

## 1) Docker (local)
Install **Docker Desktop**, then from the project root:
```bash
docker compose up --build
```
- API docs: http://localhost:8000/docs
- UI:       http://localhost:8501

Stop with `Ctrl+C`, then `docker compose down`.

## 2) Azure Container Apps
> These commands were written from memory and have **not** been run. Flags change between Azure CLI versions - check any
> command with `az <command> -h` and the current Azure docs if something fails.

Prerequisites: an Azure subscription (Azure for Students works) and the Azure CLI (`az login`).

```bash
# names: choose your own; the registry name must be globally unique, lowercase letters/digits only
RG=fraud-rg
LOC=westeurope
ACR=frauddetectionacr123
ENV=fraud-env

az group create -n $RG -l $LOC
az acr create -g $RG -n $ACR --sku Basic --admin-enabled true

# build the images in the cloud (no local Docker needed)
az acr build -r $ACR -t fraud-api:v1 .
az acr build -r $ACR -t fraud-ui:v1 -f Dockerfile.ui .

az containerapp env create -g $RG -n $ENV -l $LOC

ACR_USER=$(az acr credential show -n $ACR --query username -o tsv)
ACR_PASS=$(az acr credential show -n $ACR --query "passwords[0].value" -o tsv)

# API
az containerapp create -g $RG -n fraud-api --environment $ENV \
  --image $ACR.azurecr.io/fraud-api:v1 \
  --registry-server $ACR.azurecr.io --registry-username $ACR_USER --registry-password $ACR_PASS \
  --target-port 8000 --ingress external --min-replicas 1

API_FQDN=$(az containerapp show -g $RG -n fraud-api --query properties.configuration.ingress.fqdn -o tsv)

# UI (talks to the API through its public URL)
az containerapp create -g $RG -n fraud-ui --environment $ENV \
  --image $ACR.azurecr.io/fraud-ui:v1 \
  --registry-server $ACR.azurecr.io --registry-username $ACR_USER --registry-password $ACR_PASS \
  --target-port 8501 --ingress external --min-replicas 1 \
  --env-vars API_URL=https://$API_FQDN
```
Get the UI link with:
`az containerapp show -g $RG -n fraud-ui --query properties.configuration.ingress.fqdn -o tsv`

Cost tips: delete everything when you are done (`az group delete -n $RG`), and keep an eye on the free credits.
The API has no authentication - fine for a demo, not for production.
