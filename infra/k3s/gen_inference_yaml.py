import yaml

nodes = [f"pi-{i}" for i in range(1, 9)]

template = {
    "apiVersion": "apps/v1",
    "kind": "Deployment",
    "metadata": {"name": "", "namespace": "edge-ai"},
    "spec": {
        "replicas": 1,
        "selector": {"matchLabels": {"app": ""}},
        "template": {
            "metadata": {"labels": {"app": ""}},
            "spec": {
                "containers": [{
                    "name": "inference",
                    "image": "yourrepo/inference:latest",
                    "env": [{"name": "NODE_NAME", "value": ""}, {"name": "MODEL_NAME", "value": "mobilenet_v3"}],
                    "ports": [{"containerPort": 8080}, {"containerPort": 8001}]
                }]
            }
        }
    }
}

for node in nodes:
    d = template.copy()
    d["metadata"]["name"] = f"inference-{node}"
    d["spec"]["selector"]["matchLabels"]["app"] = f"inference-{node}"
    d["spec"]["template"]["metadata"]["labels"]["app"] = f"inference-{node}"
    d["spec"]["template"]["spec"]["containers"][0]["env"][0]["value"] = node

    with open(f"infra/k3s/inference-{node}.yaml", "w") as f:
        yaml.safe_dump(d, f)
