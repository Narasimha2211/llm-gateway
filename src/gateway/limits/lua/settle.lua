--[[
settle.lua: reconcile a reservation from admit.lua against actual usage. Idempotent.

delta = actual - reserved. A negative delta refunds the TPM bucket and the budgets. A positive delta
(under-estimate) charges them, which can push the TPM bucket into debt so later requests are throttled
fairly. The RPM token is never refunded: a failed request still costs one request.

KEYS[1]  tpm bucket          HASH {tokens, ts}
KEYS[2]  daily spend         STRING int micro-USD
KEYS[3]  monthly spend       STRING int micro-USD
KEYS[4]  reservation         HASH {tokens, cost_micro, ...}

ARGV[1]  actual_tokens        int >= 0
ARGV[2]  actual_cost_micro    int >= 0
ARGV[3]  tpm_limit            < 0 = unlimited
ARGV[4]  day_ttl_s
ARGV[5]  month_ttl_s

Returns {settled, delta_tokens, delta_cost_micro}
  settled = 0 when the reservation is gone (already settled or expired): nothing changes.

The caller must pass the same budget keys used at admit time (also stored in the reservation), so a
request that straddles midnight settles against the day it was admitted in.
--]]

local WINDOW_MS = 60000

local function now_ms()
  local t = redis.call('TIME')
  return tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
end

local function store(key, tokens, cap, now)
  redis.call('HSET', key, 'tokens', tokens, 'ts', now)
  redis.call('PEXPIRE', key, math.ceil((cap - tokens) * WINDOW_MS / cap) + 1000)
end

local resv = redis.call('HMGET', KEYS[4], 'tokens', 'cost_micro')
if not resv[1] then
  return {0, 0, 0}
end

local actual_tokens = tonumber(ARGV[1])
local actual_cost = tonumber(ARGV[2])
local tpm_limit = tonumber(ARGV[3])

local delta_tokens = actual_tokens - tonumber(resv[1])
local delta_cost = actual_cost - tonumber(resv[2])

-- TPM bucket: refill lazily to "now", then apply the delta, capped at the bucket size.
if tpm_limit > 0 and delta_tokens ~= 0 then
  local now = now_ms()
  local v = redis.call('HMGET', KEYS[1], 'tokens', 'ts')
  local tokens, ts = tonumber(v[1]), tonumber(v[2])
  if tokens == nil or ts == nil then
    -- Bucket expired, so it is full. A refund has nothing to add; an overage still becomes debt.
    if delta_tokens > 0 then
      store(KEYS[1], tpm_limit - delta_tokens, tpm_limit, now)
    end
  else
    tokens = math.min(tpm_limit, tokens + math.max(0, now - ts) * tpm_limit / WINDOW_MS)
    store(KEYS[1], math.min(tpm_limit, tokens - delta_tokens), tpm_limit, now)
  end
end

-- Budgets: apply the delta, never below zero (counters may have been lost and rehydrated).
if delta_cost ~= 0 then
  local budget_keys = {KEYS[2], KEYS[3]}
  local ttls = {tonumber(ARGV[4]), tonumber(ARGV[5])}
  for i = 1, 2 do
    local v = redis.call('INCRBY', budget_keys[i], delta_cost)
    if v < 0 then
      redis.call('SET', budget_keys[i], 0)
    end
    redis.call('EXPIRE', budget_keys[i], ttls[i])
  end
end

redis.call('DEL', KEYS[4])
return {1, delta_tokens, delta_cost}
