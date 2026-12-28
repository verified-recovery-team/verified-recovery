# Online Boutique Service Dependency Graph

- Version: v0.10.7
- Nodes: 11
- gRPC dependencies: 14
- Datastore dependencies: 1

```mermaid
flowchart LR
  subgraph Services
    adservice[adservice]
    cartservice[cartservice]
    checkoutservice[checkoutservice]
    currencyservice[currencyservice]
    emailservice[emailservice]
    frontend[frontend]
    paymentservice[paymentservice]
    productcatalogservice[productcatalogservice]
    recommendationservice[recommendationservice]
    shippingservice[shippingservice]
  end
  subgraph Datastores
    redis["redis-cart (datastore)"]
  end
  frontend -->|"unpaired (0/259)"| adservice
  frontend -->|"unpaired (0/394)"| cartservice
  frontend -->|"confirmed (16/16)"| checkoutservice
  frontend -->|"unpaired (0/1314)"| currencyservice
  frontend -->|"partially_observed (2047/2065)"| productcatalogservice
  frontend -->|"partially_observed (309/316)"| recommendationservice
  frontend -->|"unpaired (0/91)"| shippingservice
  checkoutservice -->|"unpaired (0/32)"| cartservice
  checkoutservice -->|"unpaired (0/49)"| currencyservice
  checkoutservice -->|"confirmed (16/16)"| emailservice
  checkoutservice -->|"unpaired (0/16)"| paymentservice
  checkoutservice -->|"confirmed (33/33)"| productcatalogservice
  checkoutservice -->|"unpaired (0/32)"| shippingservice
  recommendationservice -->|"confirmed (309/309)"| productcatalogservice
  cartservice -->|datastore| redis
```

Trace status describes client/server span pairing, not whether the architecture dependency exists.
