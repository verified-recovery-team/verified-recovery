# Musab's Devlog

## Entry 1: Installing Chaos Mesh and the first pod-kill experiment

**Date:** 2026-11-22

### Goal

Install Chaos Mesh on the minikube cluster, run the first fault-injection experiment by killing a pod of the `cartservice` service, and observe its effect in Grafana.

### Environment

- Kubernetes version `v1.37.0`, container runtime `docker://29.7.2`.
- Chaos Mesh version `2.8.8` (both the Helm chart and the application).
- Prometheus and Grafana installed through kube-prometheus-stack, chart version `93.7.0`.

### Steps

1. Created `telemetry/chaos-mesh-values.yaml` with `runtime: docker`, `socketPath: /var/run/docker.sock`, and `securityMode: false`. Disabling the dashboard security mode is acceptable here only because the cluster is local and used for experiments.
2. Created the `chaos-mesh` namespace and installed the chart with a pinned version so the installation is reproducible.
3. Checked the target pod's label before writing the experiment: `cartservice` carries the label `app=cartservice`.
4. Created `telemetry/chaos/pod-kill-cartservice.yaml` of kind `PodChaos`, with action `pod-kill` and mode `one`, restricting the target to the `default` namespace only.
5. Applied the experiment while watching the pods in a second terminal tab, then deleted the experiment object and confirmed that all 12 pods in `default` were back to `Running`.

Commands, in order:

```bash
kubectl create namespace chaos-mesh
helm install chaos-mesh chaos-mesh/chaos-mesh -n chaos-mesh -f telemetry/chaos-mesh-values.yaml --version 2.8.8
kubectl get pods -n chaos-mesh
kubectl get pods -n default --show-labels
kubectl apply -f telemetry/chaos/pod-kill-cartservice.yaml
kubectl get pods -n default -w
kubectl delete -f telemetry/chaos/pod-kill-cartservice.yaml
kubectl get podchaos -A
```

### Results

- All six Chaos Mesh pods reached `Running` with zero restarts, the chaos CRDs were registered at `v1alpha1`, and the dashboard opened at `localhost:2333`.
- After the experiment, the old pod `cartservice-574c7f4cdd-7g5vj` went into `Terminating`, and the new pod `cartservice-574c7f4cdd-tzdjd` replaced it and reached `Running` within seconds.
- In Grafana, the new pod's CPU line started at about 0.15, peaked at about 0.22 after startup, then settled near 0.02. These values are approximate and were read from the graph.
- The metrics `kube_pod_info` and `container_cpu_usage_seconds_total` both showed the old pod ending and the new pod starting at about the time of the experiment.
- Screenshot saved as `docs/img/musab-chaos-podkill.png`.

### Problems and how they were handled

- **`chaos-daemon` stuck pulling its image:** the pod went into `ImagePullBackOff` with the error `context canceled` while pulling an image of about 607 MB. We changed nothing and waited; the pull completed after roughly 7 minutes and the pod started. The likely cause is a slow internet connection, but we did not confirm it.
- **The old pod lingering in the CPU metric:** the deleted pod's line stayed visible for several minutes (roughly three to four, judging by the graphs) after its raw metric ended. The custom recording rule `node_namespace_pod_container:container_cpu_usage_seconds_total:sum_irate` uses `irate` over a 5-minute window, which is consistent with what we saw. This explanation comes from reading the rule and comparing graphs, not from a precise measurement. The behavior may mislead the diagnosis model's training data later, so it will be raised with Khaled.
- **A file missing from `git status`:** after creating `chaos-mesh-values.yaml`, the file did not appear in the first check, then appeared when using the `-uall` option. The cause is still unknown.

### Next step

Khaled's review and merge of the first pull request (Chaos Mesh files only), then the `NetworkChaos` and `StressChaos` experiments if time allows, then the OpenTelemetry phase.
