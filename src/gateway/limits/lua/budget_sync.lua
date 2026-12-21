--[[
budget_sync.lua: raise a team's Redis spend counters to at least the durable spend in Postgres.

Redis holds committed + reserved spend and is normally ahead of Postgres (the audit writer batches).
If Redis lost data (restart without persistence, failover, eviction), its counters fall below the
durable total; this lifts them back. "max" semantics make it safe to run at any time, from any replica,
any number of times: it never lowers a counter, so in-flight reservations are never released.

KEYS[1]  daily spend     STRING int micro-USD
KEYS[2]  monthly spend   STRING int micro-USD

ARGV[1]  durable_day_micro     int >= 0 (from team_spend_daily, today)
ARGV[2]  durable_month_micro   int >= 0 (from team_spend_daily, month to date)
ARGV[3]  day_ttl_s
ARGV[4]  month_ttl_s

Returns {raised_day, raised_month}: micro-USD added to each counter (0 if Redis was already ahead).
--]]

local function lift(key, durable, ttl)
  local current = tonumber(redis.call('GET', key) or '0')
  local added = 0
  if durable > current then
    added = durable - current
    redis.call('INCRBY', key, added)
  end
  if added > 0 or redis.call('TTL', key) == -1 then
    redis.call('EXPIRE', key, ttl)
  end
  return added
end

local day = lift(KEYS[1], tonumber(ARGV[1]), tonumber(ARGV[3]))
local month = lift(KEYS[2], tonumber(ARGV[2]), tonumber(ARGV[4]))
return {day, month}
