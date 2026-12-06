# Render: start `llm-gateway serve --port 8080` (fresh DB), then `vhs docs/demo.tape`
Output docs/demo.gif
Set Shell "bash"
Set FontSize 15
Set Width 1200
Set Height 640
Set Padding 18
Set Theme "Catppuccin Mocha"
Set TypingSpeed 35ms

Hide
Type "export PS1='$ ' ADMIN='Authorization: Bearer change-me-admin-key' CT='Content-Type: application/json'" Enter
Type `chat(){ curl -s -i localhost:8080/v1/chat/completions -H "Authorization: Bearer $KEY" -H "$CT" -d "{\"model\":\"$1\",\"temperature\":0,\"messages\":[{\"role\":\"user\",\"content\":\"$2\"}]}" | grep -iE '^x-gateway-(provider|model|attempts|cost-usd|cache|budget)|"content"' | sed -E 's/.*"content":"([^"]*)".*/  -> \1/'; }` Enter
Type "clear" Enter
Show

Type "# 1. Create a tenant API key with a rate limit and a $5 monthly budget" Enter
Sleep 300ms
Type `KEY=$(curl -s -X POST localhost:8080/admin/keys -H "$ADMIN" -H "$CT" -d '{"name":"demo","tenant":"acme","rate_limit_rpm":60,"monthly_budget_usd":5}' | jq -r .key); echo ${KEY:0:12}...` Enter
Sleep 1.2s
Type "# 2. OpenAI-compatible chat call: provider, cost and budget come back as headers" Enter
Type `chat fast "What is the capital of France?"` Enter
Sleep 2.5s
Type "# 3. Same request again: served from cache, costs nothing" Enter
Type `chat fast "What is the capital of France?"` Enter
Sleep 2.5s
Type "# 4. Primary providers fail: the circuit breaker falls back to a healthy one" Enter
Type `chat demo-fallback "hello"` Enter
Sleep 3.5s
