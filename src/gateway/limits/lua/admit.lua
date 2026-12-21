--[[
admit.lua: atomic, all-or-nothing request admission.

Checks the RPM bucket, the TPM bucket (against the *estimated* tokens), the daily budget and the monthly
budget. Nothing is deducted unless every check passes. On success, it records an in-flight reservation
that settle.lua later reconciles against actual usage.

KEYS[1]  rpm bucket          HASH {tokens, ts}
KEYS[2]  tpm bucket          HASH {tokens, ts}  (tokens may be negative = debt from under-estimates)
KEYS[3]  daily spend         STRING int micro-USD (committed + reserved)
KEYS[4]  monthly spend       STRING int micro-USD
KEYS[5]  reservation         HASH {tokens, cost_micro, day_key, month_key, admitted_at}

ARGV[1]  rpm_limit            requests/min; < 0 = unlimited, 0 = blocked
ARGV[2]  tpm_limit            tokens/min;   < 0 = unlimited, 0 = blocked
ARGV[3]  est_tokens           int >= 0
ARGV[4]  est_cost_micro       int >= 0
ARGV[5]  day_limit_micro      int; < 0 = unlimited
ARGV[6]  month_limit_micro    int; < 0 = unlimited
ARGV[7]  reservation_ttl_s
ARGV[8]  day_ttl_s
ARGV[9]  month_ttl_s

Returns {allowed, reason, retry_after_ms, rpm_remaining, tpm_remaining}
  allowed         1 | 0
  reason          ok | duplicate | rpm | tpm | budget_daily | budget_monthly
  retry_after_ms  ms until the limiting bucket can admit; 0 for budgets; -1 if waiting can never help
  *_remaining     whole tokens left after this call; -1 when that limit is unlimited

Time is read from the Redis server (TIME), so every gateway replica shares one clock.
--]]

local WINDOW_MS = 60000

local function now_ms()
  local t = redis.call('TIME')
  return tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
end

-- Current bucket level after lazy refill (read-only). A missing bucket is full.
local function level(key, cap, now)
  local v = redis.call('HMGET', key, 'tokens', 'ts')
  local tokens, ts = tonumber(v[1]), tonumber(v[2])
  if tokens == nil or ts == nil then
    return cap
  end
  return math.min(cap, tokens + math.max(0, now - ts) * cap / WINDOW_MS)
end

local function store(key, tokens, cap, now)
  redis.call('HSET', key, 'tokens', tokens, 'ts', now)
  -- Keep the key until it would have refilled to full: expiring earlier would forgive debt.
  redis.call('PEXPIRE', key, math.ceil((cap - tokens) * WINDOW_MS / cap) + 1000)
end

local function wait_ms(need, have, cap)
  return math.ceil((need - have) * WINDOW_MS / cap)
end

local function remaining(lvl)
  if lvl == nil then return -1 end
  return math.max(0, math.floor(lvl))
end

local rpm_limit = tonumber(ARGV[1])
local tpm_limit = tonumber(ARGV[2])
local est_tokens = tonumber(ARGV[3])
local est_cost = tonumber(ARGV[4])
local day_limit = tonumber(ARGV[5])
local month_limit = tonumber(ARGV[6])

-- Idempotency: a retried admit for the same request id must not double-charge.
if redis.call('EXISTS', KEYS[5]) == 1 then
  return {1, 'duplicate', 0, -1, -1}
end

local now = now_ms()

-- 1) Rate limits (read-only evaluation).
local rpm_lvl, tpm_lvl = nil, nil
if rpm_limit >= 0 then
  if rpm_limit == 0 then return {0, 'rpm', -1, 0, -1} end
  rpm_lvl = level(KEYS[1], rpm_limit, now)
end
if tpm_limit >= 0 then
  if tpm_limit == 0 then return {0, 'tpm', -1, remaining(rpm_lvl), 0} end
  tpm_lvl = level(KEYS[2], tpm_limit, now)
end

if rpm_lvl ~= nil and rpm_lvl < 1 then
  return {0, 'rpm', wait_ms(1, rpm_lvl, rpm_limit), 0, remaining(tpm_lvl)}
end
if tpm_lvl ~= nil then
  -- A request larger than the whole bucket is admitted against a *full* bucket (then runs into debt)
  -- instead of being starved forever.
  local need = math.min(est_tokens, tpm_limit)
  if tpm_lvl < need then
    return {0, 'tpm', wait_ms(need, tpm_lvl, tpm_limit), remaining(rpm_lvl), remaining(tpm_lvl)}
  end
end

-- 2) Budgets (integer micro-USD; reservations of in-flight requests are already included).
local spent_day = tonumber(redis.call('GET', KEYS[3])) or 0
local spent_month = tonumber(redis.call('GET', KEYS[4])) or 0
if day_limit >= 0 and spent_day + est_cost > day_limit then
  return {0, 'budget_daily', 0, remaining(rpm_lvl), remaining(tpm_lvl)}
end
if month_limit >= 0 and spent_month + est_cost > month_limit then
  return {0, 'budget_monthly', 0, remaining(rpm_lvl), remaining(tpm_lvl)}
end

-- 3) Commit: only reached when every check passed.
if rpm_lvl ~= nil then
  rpm_lvl = rpm_lvl - 1
  store(KEYS[1], rpm_lvl, rpm_limit, now)
end
if tpm_lvl ~= nil then
  tpm_lvl = tpm_lvl - est_tokens
  store(KEYS[2], tpm_lvl, tpm_limit, now)
end

-- Spend is always tracked (even when unlimited) for metrics and rehydration.
redis.call('INCRBY', KEYS[3], est_cost)
redis.call('EXPIRE', KEYS[3], tonumber(ARGV[8]))
redis.call('INCRBY', KEYS[4], est_cost)
redis.call('EXPIRE', KEYS[4], tonumber(ARGV[9]))

redis.call('HSET', KEYS[5],
  'tokens', est_tokens,
  'cost_micro', est_cost,
  'day_key', KEYS[3],
  'month_key', KEYS[4],
  'admitted_at', now)
redis.call('EXPIRE', KEYS[5], tonumber(ARGV[7]))

return {1, 'ok', 0, remaining(rpm_lvl), remaining(tpm_lvl)}
