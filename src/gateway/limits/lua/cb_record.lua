--[[
cb_record.lua: record the outcome of a provider call.

Only provider-health failures are reported here as 'failure': 5xx, 429, timeouts and connection errors.
Client 4xx errors must not be recorded at all.

  CLOSED     success resets the failure count. A failure is counted in a fixed window that starts
             at the first failure; at failure_threshold the breaker goes OPEN with base cooldown.
  HALF_OPEN  success goes CLOSED (cooldown resets to base). Failure re-opens the breaker with
             doubled cooldown (exponential, capped at max_cooldown_ms).
  OPEN       results from calls that started before the breaker opened are ignored.

KEYS[1]  breaker   HASH (see cb_acquire.lua)

ARGV[1]  outcome            'success' | 'failure'
ARGV[2]  failure_threshold
ARGV[3]  window_ms
ARGV[4]  base_cooldown_ms
ARGV[5]  max_cooldown_ms

Returns {state, prev_state}
--]]

local function now_ms()
  local t = redis.call('TIME')
  return tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
end

local key = KEYS[1]
local outcome = ARGV[1]
local threshold = tonumber(ARGV[2])
local window = tonumber(ARGV[3])
local base_cooldown = tonumber(ARGV[4])
local max_cooldown = tonumber(ARGV[5])

if outcome ~= 'success' and outcome ~= 'failure' then
  return redis.error_reply('ERR cb_record: outcome must be success|failure, got ' .. tostring(outcome))
end

local v = redis.call('HMGET', key, 'state', 'failures', 'window_start_ms', 'cooldown_ms')
local state = v[1] or 'closed'

if state == 'open' then
  return {'open', 'open'}
end

if outcome == 'success' then
  if state == 'half_open' then
    redis.call('HSET', key, 'state', 'closed', 'failures', 0, 'cooldown_ms', base_cooldown, 'probes', 0)
    return {'closed', 'half_open'}
  end
  if (tonumber(v[2]) or 0) > 0 then -- avoid a write on every healthy call
    redis.call('HSET', key, 'failures', 0)
  end
  return {'closed', 'closed'}
end

-- failure
local now = now_ms()

if state == 'half_open' then
  local cooldown = math.min(math.max(tonumber(v[4]) or base_cooldown, base_cooldown) * 2, max_cooldown)
  redis.call('HSET', key, 'state', 'open', 'opened_at_ms', now, 'cooldown_ms', cooldown, 'probes', 0)
  return {'open', 'half_open'}
end

-- CLOSED
local failures = tonumber(v[2]) or 0
local window_start = tonumber(v[3])
if failures == 0 or window_start == nil or now - window_start > window then
  failures = 1
  window_start = now
else
  failures = failures + 1
end

if failures >= threshold then
  redis.call('HSET', key,
    'state', 'open', 'opened_at_ms', now, 'cooldown_ms', base_cooldown,
    'failures', 0, 'window_start_ms', now, 'probes', 0)
  return {'open', 'closed'}
end

redis.call('HSET', key, 'failures', failures, 'window_start_ms', window_start)
return {'closed', 'closed'}
