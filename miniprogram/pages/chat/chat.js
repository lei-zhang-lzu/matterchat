const api = require("../../utils/api");

Page({
  data: {
    sessionId: "",
    formula: "",
    spaceGroup: "",
    mpQuery: "Si",
    input: "",
    messages: [],
    loading: false,
    inferring: false,
    inferStatus: "",
    hits: []
  },

  onLoad() {
    this._activePoll = null;
    this.bootstrap();
  },

  onUnload() {
    this.abortInference(false);
  },

  async bootstrap() {
    try {
      await api.health();
      this.addSystem("后端已连接。可输入化学式加载材料，或直接提问。");
      await this.loadDefaultMaterial();
    } catch (e) {
      this.addSystem("无法连接后端，请检查 app.js 中的 apiBase 与服务器 HTTPS 配置。");
    }
  },

  async loadDefaultMaterial() {
    this.setData({ loading: true });
    try {
      const res = await api.fetchMp("mp-149");
      this.applySession(res);
      this.addSystem(`已加载 ${res.material.formula} (${res.material.space_group})`);
    } catch (e) {
      this.addSystem(`默认材料加载失败: ${JSON.stringify(e.detail || e)}`);
    } finally {
      this.setData({ loading: false });
    }
  },

  applySession(res) {
    if (!res.material) return;
    this.setData({
      sessionId: res.material.session_id,
      formula: res.material.formula,
      spaceGroup: res.material.space_group || "",
      hits: res.hits || []
    });
  },

  onMpInput(e) {
    this.setData({ mpQuery: e.detail.value });
  },

  async onFetchMp() {
    const query = this.data.mpQuery.trim();
    if (!query) return;
    this.setData({ loading: true });
    try {
      const listRes = await api.fetchMp(query, 1, true);
      if (listRes.hits.length > 1) {
        this.setData({ hits: listRes.hits });
        this.addSystem(`找到 ${listRes.hits.length} 条候选，已选第 1 条。可在 hits 列表中查看。`);
      }
      const res = await api.fetchMp(query, 1, false);
      this.applySession(res);
      this.addSystem(`已加载 ${res.material.formula} (${res.material.space_group})`);
    } catch (e) {
      this.addSystem(`加载失败: ${JSON.stringify(e.detail || e)}`);
    } finally {
      this.setData({ loading: false });
    }
  },

  onInput(e) {
    this.setData({ input: e.detail.value });
  },

  onSuggest(e) {
    const q = (e.currentTarget.dataset.q || "").trim();
    if (!q) return;
    this.setData({ input: q }, () => this.onSend());
  },

  formatElapsed(sec) {
    const total = Math.max(0, Math.floor(sec || 0));
    const m = Math.floor(total / 60);
    const s = total % 60;
    if (m > 0) {
      return `${m} 分 ${s} 秒`;
    }
    return `${s} 秒`;
  },

  abortInference(showMessage = true) {
    if (this._activePoll && typeof this._activePoll.cancel === "function") {
      this._activePoll.cancel();
    }
    this._activePoll = null;
    this.setData({
      inferring: false,
      inferStatus: showMessage ? "已停止等待" : ""
    });
  },

  onCancelInfer() {
    this.abortInference(true);
    this.addSystem("已请求停止，不再等待本次推理结果。");
    this.setData({ loading: false });
  },

  async onSend() {
    const question = this.data.input.trim();
    if (!question || !this.data.sessionId || this.data.inferring) return;

    this.addMessage("user", question);
    this.setData({
      input: "",
      loading: true,
      inferring: true,
      inferStatus: "正在排队…"
    });

    try {
      const start = await api.startChatJob(this.data.sessionId, question, true);
      const poll = api.pollChatJob(start.job_id, {
        onProgress: (status, elapsedSec) => {
          const label = status === "running" ? "推理中" : "排队中";
          this.setData({
            inferStatus: `${label}，已等待 ${this.formatElapsed(elapsedSec)}`
          });
        }
      });
      this._activePoll = poll;

      const res = await poll;
      this._activePoll = null;

      if (res.mapped && res.en_prompt !== res.question) {
        this.addSystem(`[EN] ${res.en_prompt}`);
      }
      if (res.cache_hit) {
        this.addSystem("已使用缓存结果，相同结构无需重复推理");
      }
      this.addMessage("assistant", res.answer);
    } catch (e) {
      this._activePoll = null;
      if (e && e.cancelled) {
        return;
      }
      const raw = e.detail || e.errMsg || e;
      const text = typeof raw === "string" ? raw : JSON.stringify(raw);
      if (text.toLowerCase().includes("network_changed") || text.includes("-21")) {
        this.addMessage(
          "assistant",
          "网络切换导致请求中断（ERR_NETWORK_CHANGED）。请保持 WiFi 稳定后重试；真机调试请确认 apiBase 为本机局域网 IP。"
        );
        return;
      }
      this.addMessage("assistant", `出错: ${text}`);
    } finally {
      this.setData({
        loading: false,
        inferring: false,
        inferStatus: ""
      });
    }
  },

  addMessage(role, content) {
    const messages = this.data.messages.concat({ role, content });
    this.setData({ messages });
  },

  addSystem(content) {
    this.addMessage("system", content);
  }
});
