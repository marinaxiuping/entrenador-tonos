# Verificación del despliegue en Kubernetes

Ejecución del 2026-11-29 en minikube (Kubernetes 1.37.0, un nodo, driver Docker) con la imagen `tonos-app:0.2.0`, construida desde el Dockerfile del repositorio.

## Despliegue

```text
$ minikube image load tonos-app:0.2.0
$ kubectl apply -k deploy/k8s
namespace/tonos created
service/tonos-api created
persistentvolumeclaim/tonos-logs created
deployment.apps/tonos-api created
cronjob.batch/tonos-monitor created
$ kubectl rollout status deployment/tonos-api -n tonos
deployment "tonos-api" successfully rolled out
$ kubectl get pods,svc,pvc,cronjob -n tonos
pod/tonos-api-fbf886d98-nz89v   1/1     Running   0          25s
service/tonos-api   ClusterIP   10.109.0.88   <none>        80/TCP    25s
persistentvolumeclaim/tonos-logs   Bound    ...   1Gi   RWO   standard
cronjob.batch/tonos-monitor   0 * * * *   False   0   <none>   25s
```

Las tres probes (arranque, disponibilidad y vida) apuntan a `/api/health`. El pod quedó `ready=true` sin reinicios.

## Servicio y logs

```text
$ kubectl port-forward -n tonos service/tonos-api 18080:80
$ curl http://localhost:18080/api/health
{"status":"ok"}
```

Después se enviaron 120 peticiones a `POST /api/analyze` con la misma vocal sintética de tono 2 (`tests/test_latency.py`) y tonos objetivo rotando de 1 a 4. Las 120 respondieron 200, y el log JSONL del volumen quedó con 121 líneas: `modelo_cargado` más 120 `prediccion`. Una de ellas:

```json
{"ts": "2026-11-29T19:32:32.820+00:00", "level": "INFO", "logger": "tonos.api", "message": "prediccion", "endpoint": "/api/analyze", "model_version": 1, "latency_ms": 8.6, "tone": 2, "confidence": 0.9748, "target_tone": 1, "correct": false}
```

## Monitorización (CronJob)

```text
$ kubectl create job -n tonos --from=cronjob/tonos-monitor monitor-manual
$ kubectl get job -n tonos monitor-manual
monitor-manual   Failed   0/1   3s
$ kubectl logs -n tonos job/monitor-manual
{"level": "WARNING", "message": "alerta_drift", "detalle": "drift de confianza: PSI 10.038 > 0.25", "model_version": 1}
{"level": "WARNING", "message": "alerta_drift", "detalle": "drift de tonos predichos: PSI 6.920 > 0.25", "model_version": 1}
{"level": "INFO", "message": "informe_monitorizacion", "model_version": 1, "n_events": 120, "tone_distribution": [0.0, 1.0, 0.0, 0.0], "confidence_histogram": [0.0, 0.0, 0.0, 1.0, 0.0], "mean_confidence": 0.9748, "latency_ms_p50": 8.2, "latency_ms_p95": 16.5, "target_tone_hit_rate": 0.25, ...}
```

Es el resultado esperado. El tráfico de prueba es siempre la misma grabación, con un único tono predicho y la confianza en un único tramo, así que se aleja mucho del baseline out-of-fold de Tone Perfect: tonos al 25 % y el 86 % de las predicciones por encima de 0,99. El Job queda `Failed` porque `tonos-monitor` sale con código 1 cuando hay alerta. El informe quedó en `/var/log/tonos/informes/ultimo.json`, dentro del volumen.

Para retirar el despliegue: `kubectl delete -k deploy/k8s`.
