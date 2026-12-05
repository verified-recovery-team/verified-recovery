import pytest
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock

from kubernetes.client import CoreV1Api, AppsV1Api
from kubernetes.client.exceptions import ApiException

from orchestrator.app.integrations.kubernetes import KubernetesIntegration


RESTART_ANNOTATION = "kubectl.kubernetes.io/restartedAt"


@pytest.fixture
def mock_k8s_api():
    mock_core_api = MagicMock(spec=CoreV1Api)
    mock_apps_api = MagicMock(spec=AppsV1Api)
    return mock_apps_api, mock_core_api


def make_deployment_response(
    name="cartservice",
    namespace="default",
    replicas=1,
    restarted_at=None,
):
    annotations = {}
    if restarted_at is not None:
        annotations[RESTART_ANNOTATION] = restarted_at

    return SimpleNamespace(
        metadata=SimpleNamespace(name=name, namespace=namespace),
        spec=SimpleNamespace(
            replicas=replicas,
            template=SimpleNamespace(metadata=SimpleNamespace(annotations=annotations)),
        ),
    )


# Pod listing tests


def test_list_pods_returns_pod_data(mock_k8s_api):
    mock_apps_api, mock_core_api = mock_k8s_api

    fake_pod = SimpleNamespace(
        metadata=SimpleNamespace(name="paymentservice"),
        status=SimpleNamespace(
            phase="Running",
            container_statuses=[
                SimpleNamespace(restart_count=2),
                SimpleNamespace(restart_count=3),
            ],
        ),
    )

    mock_core_api.list_namespaced_pod.return_value = SimpleNamespace(items=[fake_pod])

    k8s = KubernetesIntegration(
        core_v1_api=mock_core_api,
        apps_v1_api=mock_apps_api,
    )

    result = k8s.list_pods()

    assert result == [{"name": "paymentservice", "phase": "Running", "restarts": 5}]


def test_list_pods_uses_requested_namespace(mock_k8s_api):
    mock_apps_api, mock_core_api = mock_k8s_api

    mock_core_api.list_namespaced_pod.return_value = SimpleNamespace(items=[])

    k8s = KubernetesIntegration(
        core_v1_api=mock_core_api,
        apps_v1_api=mock_apps_api,
    )

    k8s.list_pods(namespace="payments")

    mock_core_api.list_namespaced_pod.assert_called_once_with(namespace="payments")


def test_list_pods_handles_missing_metadata(mock_k8s_api):
    mock_apps_api, mock_core_api = mock_k8s_api

    fake_pod = SimpleNamespace(
        metadata=None,
        status=SimpleNamespace(phase="Running", container_statuses=[]),
    )

    mock_core_api.list_namespaced_pod.return_value = SimpleNamespace(items=[fake_pod])

    k8s = KubernetesIntegration(
        core_v1_api=mock_core_api,
        apps_v1_api=mock_apps_api,
    )

    result = k8s.list_pods()

    assert result == [{"name": None, "phase": "Running", "restarts": 0}]


def test_list_pods_handles_missing_status(mock_k8s_api):
    mock_apps_api, mock_core_api = mock_k8s_api

    fake_pod = SimpleNamespace(
        metadata=SimpleNamespace(name="cartservice"),
        status=None,
    )

    mock_core_api.list_namespaced_pod.return_value = SimpleNamespace(items=[fake_pod])

    k8s = KubernetesIntegration(
        core_v1_api=mock_core_api,
        apps_v1_api=mock_apps_api,
    )

    result = k8s.list_pods()

    assert result == [{"name": "cartservice", "phase": None, "restarts": 0}]


# Deployment restart tests


def test_restart_deployment(mock_k8s_api):
    mock_apps_api, mock_core_api = mock_k8s_api

    timestamp = "2026-12-05T10:00:00+00:00"

    mock_apps_api.patch_namespaced_deployment.return_value = make_deployment_response(
        restarted_at=timestamp
    )

    k8s = KubernetesIntegration(
        core_v1_api=mock_core_api,
        apps_v1_api=mock_apps_api,
    )

    result = k8s.restart_deployment(name="cartservice")

    assert result == {
        "name": "cartservice",
        "namespace": "default",
        "restarted_at": timestamp,
    }


def test_restart_deployment_patch_body(mock_k8s_api):
    mock_apps_api, mock_core_api = mock_k8s_api

    mock_apps_api.patch_namespaced_deployment.return_value = make_deployment_response()

    k8s = KubernetesIntegration(
        core_v1_api=mock_core_api,
        apps_v1_api=mock_apps_api,
    )

    k8s.restart_deployment(
        name="cartservice",
        namespace="payments",
    )

    call_kwargs = mock_apps_api.patch_namespaced_deployment.call_args.kwargs

    assert call_kwargs["name"] == "cartservice"
    assert call_kwargs["namespace"] == "payments"

    body = call_kwargs["body"]

    assert set(body) == {"spec"}
    assert set(body["spec"]) == {"template"}
    assert RESTART_ANNOTATION in (body["spec"]["template"]["metadata"]["annotations"])


def test_restart_deployment_timestamp(mock_k8s_api):
    mock_apps_api, mock_core_api = mock_k8s_api

    mock_apps_api.patch_namespaced_deployment.return_value = make_deployment_response()

    k8s = KubernetesIntegration(
        core_v1_api=mock_core_api,
        apps_v1_api=mock_apps_api,
    )

    k8s.restart_deployment(name="cartservice")

    body = mock_apps_api.patch_namespaced_deployment.call_args.kwargs["body"]

    timestamp = body["spec"]["template"]["metadata"]["annotations"][RESTART_ANNOTATION]

    parsed_timestamp = datetime.fromisoformat(timestamp)

    assert parsed_timestamp.tzinfo == timezone.utc

    difference = abs((datetime.now(timezone.utc) - parsed_timestamp).total_seconds())

    assert difference < 2


# Deployment scaling tests


def test_scale_deployment(mock_k8s_api):
    mock_apps_api, mock_core_api = mock_k8s_api

    mock_apps_api.patch_namespaced_deployment.return_value = make_deployment_response(
        replicas=3
    )

    k8s = KubernetesIntegration(
        core_v1_api=mock_core_api,
        apps_v1_api=mock_apps_api,
    )

    result = k8s.scale_deployment(
        name="cartservice",
        replicas=3,
    )

    assert result == {
        "name": "cartservice",
        "namespace": "default",
        "replicas": 3,
    }

    mock_apps_api.patch_namespaced_deployment.assert_called_once_with(
        name="cartservice",
        namespace="default",
        body={"spec": {"replicas": 3}},
    )


def test_scale_deployment_uses_requested_namespace(mock_k8s_api):
    mock_apps_api, mock_core_api = mock_k8s_api

    mock_apps_api.patch_namespaced_deployment.return_value = make_deployment_response(
        namespace="payments", replicas=2
    )

    k8s = KubernetesIntegration(
        core_v1_api=mock_core_api,
        apps_v1_api=mock_apps_api,
    )

    k8s.scale_deployment(
        name="cartservice",
        replicas=2,
        namespace="payments",
    )

    mock_apps_api.patch_namespaced_deployment.assert_called_once_with(
        name="cartservice",
        namespace="payments",
        body={"spec": {"replicas": 2}},
    )


def test_scale_deployment_allows_zero(mock_k8s_api):
    mock_apps_api, mock_core_api = mock_k8s_api

    mock_apps_api.patch_namespaced_deployment.return_value = make_deployment_response(
        replicas=0
    )

    k8s = KubernetesIntegration(
        core_v1_api=mock_core_api,
        apps_v1_api=mock_apps_api,
    )

    result = k8s.scale_deployment(
        name="cartservice",
        replicas=0,
    )

    assert result["replicas"] == 0

    mock_apps_api.patch_namespaced_deployment.assert_called_once_with(
        name="cartservice",
        namespace="default",
        body={"spec": {"replicas": 0}},
    )


def test_scale_deployment_rejects_negative_replicas(mock_k8s_api):
    mock_apps_api, mock_core_api = mock_k8s_api

    k8s = KubernetesIntegration(
        core_v1_api=mock_core_api,
        apps_v1_api=mock_apps_api,
    )

    with pytest.raises(ValueError, match="cannot be negative"):
        k8s.scale_deployment(name="cartservice", replicas=-1)

    mock_apps_api.patch_namespaced_deployment.assert_not_called()


@pytest.mark.parametrize("replicas", ["2", 2.5, True, None])
def test_scale_deployment_rejects_non_integer_replicas(
    mock_k8s_api,
    replicas,
):
    mock_apps_api, mock_core_api = mock_k8s_api

    k8s = KubernetesIntegration(
        core_v1_api=mock_core_api,
        apps_v1_api=mock_apps_api,
    )

    with pytest.raises(ValueError, match="must be an integer"):
        k8s.scale_deployment(
            name="cartservice",
            replicas=replicas,
        )

    mock_apps_api.patch_namespaced_deployment.assert_not_called()


# Kubernetes API failure test


def test_API_failure(mock_k8s_api):
    mock_apps_api, mock_core_api = mock_k8s_api

    mock_apps_api.patch_namespaced_deployment.side_effect = ApiException(
        status=503,
        reason="Service Unavailable",
    )

    k8s = KubernetesIntegration(
        core_v1_api=mock_core_api,
        apps_v1_api=mock_apps_api,
    )

    with pytest.raises(ApiException) as exc_info:
        k8s.restart_deployment(name="cartservice")

    assert exc_info.value.status == 503
