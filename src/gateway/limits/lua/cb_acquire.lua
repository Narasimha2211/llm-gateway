--[[
cb_acquire.lua: may we call this provider right now?

  CLOSED     allow.
  OPEN       deny until opened_at + cooldown. After that, move to HALF_OPEN and fall through.
  HALF_OPEN  allow at most max_probes concurrent probes (atomic, so there is no thundering herd);
             deny everyone else. If a probe never reports back (its gateway crashed), its lease is
             reclaimed after probe_timeout_ms so the breaker cannot wedge in HALF_OPEN.

KEYS[1]  breaker   HASH {state, failures, window_start_ms, opened_at_ms, cooldown_ms, probes, probe_started_ms}

ARGV[1]  max_probes
ARGV[2]  probe_timeout_ms

Returns {allowed, state, retry_after_ms, is_probe, prev_state}
  state / prev_state   closed | open | half_open (they differ only on the OPEN -> HALF_OPEN transition)
  retry_after_ms       when a denied caller may try again (0 if allowed)
--]]

local function now_ms()
  local t = redis.call('TIME')
  return tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
end

local key = KEYS[1]
local max_probes = tonumber(ARGV[1])
local probe_timeout = tonumber(ARGV[2])

local v = redis.call('HMGET', key, 'state', 'opened_at_ms', 'cooldown_ms', 'probes', 'probe_started_ms')
local state = v[1] or 'closed'

if state == 'closed' then
  return {1, 'closed', 0, 0, 'closed'}
end

local prev = state
local now = now_ms()
local probes = tonumber(v[4]) or 0
local probe_started = tonumber(v[5]) or 0

if state == 'open' then
  local reopen_at = (tonumber(v[2]) or 0) + (tonumber(v[3]) or 0)
  if now < reopen_at then
    return {0, 'open', reopen_at - now, 0, 'open'}
  end
  state = 'half_open'
  probes = 0
  redis.call('HSET', key, 'state', 'half_open', 'probes', 0)
end

-- HALF_OPEN
if probes >= max_probes and now - probe_started >= probe_timeout then
  probes = 0 -- reclaim leaked probe leases
end

if probes < max_probes then
  redis.call('HSET', key, 'probes', probes + 1, 'probe_started_ms', now)
  return {1, 'half_open', 0, 1, prev}
end

return {0, 'half_open', math.max(1, probe_started + probe_timeout - now), 0, prev}
