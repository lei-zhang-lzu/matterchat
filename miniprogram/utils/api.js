const app = getApp();

const NO_TIMEOUT_MS = 0;

function resolveTimeout(options = {}) {
  if (options.noTimeout || app.globalData.matterchatNoTimeout) {
    return NO_TIMEOUT_MS;
  }
  if (options.timeout != null) {
    return options.timeout;
  }
  return app.globalData.requestTimeoutMs || 120000;
}

function isRetryableNetworkError(err) {
  const msg = JSON.stringify(err || {}).toLowerCase();
  return (
    msg.includes("err_network_changed")
    || msg.includes("network_changed")
    || msg.includes("errcode\":-21")
    || msg.includes("request:fail")
  );
}

function request(path, method, data, options = {}) {
  const base = options.base || app.globalData.apiBase;
  const timeout = resolveTimeout(options);
  const retries = options.retries != null ? options.retries : 0;

  const attempt = (left) => new Promise((resolve, reject) => {
    const reqOptions = {
      url: `${base}${path}`,
      method,
      data,
      header: {
        "content-type": "application/json",
        ...(options.header || {})
      },
      success(res) {
        if (res.statusCode >= 200 && res.statusCode < 300) {
          resolve(res.data);
        } else {
          reject(res.data || { detail: `HTTP ${res.statusCode}` });
        }
      },
      fail(err) {
        if (left > 0 && isRetryableNetworkError(err)) {
          setTimeout(() => {
            attempt(left - 1).then(resolve).catch(reject);
          }, options.retryDelayMs || 1500);
          return;
        }
        reject(err);
      }
    };
    if (timeout > 0) {
      reqOptions.timeout = timeout;
    }
    wx.request(reqOptions);
  });

  return attempt(retries);
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function health() {
  return request("/api/health", "GET", null, { timeout: 15000 });
}

function uploadCif(cifContent) {
  return request("/api/session/upload-cif", "POST", { cif_content: cifContent });
}

function fetchMp(query, pick = 1, listOnly = false) {
  return request("/api/session/fetch-mp", "POST", {
    query,
    pick,
    list_only: listOnly
  });
}

function chat(sessionId, question, zh = true, useRag = false) {
  return request(
    "/api/chat",
    "POST",
    {
      session_id: sessionId,
      question,
      zh,
      use_rag: useRag
    },
    { noTimeout: true }
  );
}

function startChatJob(sessionId, question, zh = true, useRag = false) {
  return request("/api/chat/async", "POST", {
    session_id: sessionId,
    question,
    zh,
    use_rag: useRag
  }, { timeout: 30000 });
}

function getChatJob(jobId) {
  return request(`/api/chat/jobs/${jobId}`, "GET", null, {
    timeout: 30000,
    retries: 2,
    retryDelayMs: 2000
  });
}

function cancelChatJob(jobId) {
  return request(`/api/chat/jobs/${jobId}/cancel`, "POST", {}, { timeout: 15000 });
}

function pollChatJob(jobId, options = {}) {
  const intervalMs = options.intervalMs || app.globalData.matterchatPollIntervalMs || 3000;
  const noTimeout = options.noTimeout != null
    ? options.noTimeout
    : app.globalData.matterchatNoTimeout !== false;
  const maxWaitMs = noTimeout
    ? null
    : (options.maxWaitMs || app.globalData.matterchatMaxWaitMs || 600000);
  const onProgress = options.onProgress;

  const startedAt = Date.now();

  return new Promise((resolve, reject) => {
    let stopped = false;
    let timer = null;

    const stop = () => {
      stopped = true;
      if (timer) {
        clearTimeout(timer);
        timer = null;
      }
    };

    const pollOnce = () => {
      if (stopped) {
        return;
      }
      getChatJob(jobId)
        .then((st) => {
          if (stopped) {
            return;
          }
          const elapsedSec = st.elapsed_sec != null
            ? st.elapsed_sec
            : Math.round((Date.now() - startedAt) / 1000);
          if (typeof onProgress === "function") {
            onProgress(st.status, elapsedSec);
          }
          if (st.status === "done" && st.result) {
            stop();
            resolve(st.result);
            return;
          }
          if (st.status === "cancelled") {
            stop();
            reject({ cancelled: true, detail: "已取消推理" });
            return;
          }
          if (st.status === "error") {
            stop();
            reject({ detail: st.error || "推理失败" });
            return;
          }
          if (maxWaitMs != null && Date.now() - startedAt >= maxWaitMs) {
            stop();
            cancelChatJob(jobId).catch(() => {});
            reject({ detail: "等待超时，已尝试取消任务" });
            return;
          }
          timer = setTimeout(pollOnce, intervalMs);
        })
        .catch((err) => {
          if (stopped) {
            return;
          }
          if (maxWaitMs != null && Date.now() - startedAt >= maxWaitMs) {
            stop();
            reject({ detail: "等待超时" });
            return;
          }
          timer = setTimeout(pollOnce, intervalMs);
        });
    };

    pollOnce();

    resolve.cancel = () => {
      stop();
      cancelChatJob(jobId).catch(() => {});
      reject({ cancelled: true, detail: "已取消推理" });
    };
  });
}

module.exports = {
  health,
  uploadCif,
  fetchMp,
  chat,
  startChatJob,
  getChatJob,
  cancelChatJob,
  pollChatJob,
  sleep
};
