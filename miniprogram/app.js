App({
  globalData: {
    // 部署后改为你的 HTTPS 域名，并在微信公众平台配置 request 合法域名
    apiBase: "https://your-domain.com",
    // 材料推理：true = 永不超时（轮询等待）；false 时最多 matterchatMaxWaitMs
    matterchatNoTimeout: true,
    matterchatPollIntervalMs: 3000,
    matterchatMaxWaitMs: 600000,
    requestTimeoutMs: 120000
  }
});
