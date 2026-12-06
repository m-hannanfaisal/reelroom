-- ReelRoom GPU job queue. Run this once in the Supabase SQL editor.
-- Only the server-side secret key touches these objects: RLS is on and there are no policies,
-- so the public (anon) key can read and write nothing here.

create extension if not exists pgcrypto;

create table if not exists public.jobs (
    id           uuid primary key default gen_random_uuid(),
    run_id       text not null,
    kind         text not null check (kind in ('image', 'clip')),
    prompt       text not null,
    input_path   text,                 -- object path in the `assets` bucket (clips: the scene image)
    params       jsonb not null default '{}'::jsonb,  -- size, steps, frames, negative prompt
    status       text not null default 'pending'
                 check (status in ('pending', 'running', 'done', 'failed')),
    result_path  text,                 -- object path in the `assets` bucket
    attempts     integer not null default 0,
    error        text,
    gpu_seconds  real,
    locked_at    timestamptz,
    created_at   timestamptz not null default now(),
    updated_at   timestamptz not null default now()
);

create index if not exists jobs_status_created_idx on public.jobs (status, created_at);
create index if not exists jobs_run_idx on public.jobs (run_id);

alter table public.jobs enable row level security;
-- No policies on purpose.

-- The secret key acts as service_role. Newer projects do not grant it new tables by default.
grant select, insert, update, delete on table public.jobs to service_role;

create or replace function public.jobs_touch_updated_at() returns trigger
language plpgsql as $$
begin
    new.updated_at = now();
    return new;
end;
$$;

drop trigger if exists jobs_touch_updated_at on public.jobs;
create trigger jobs_touch_updated_at before update on public.jobs
    for each row execute function public.jobs_touch_updated_at();

-- Claim one pending job for a worker. Jobs stuck in `running` for more than 15 minutes
-- (the worker died) go back to `pending`, or to `failed` after 3 attempts.
create or replace function public.claim_job() returns setof public.jobs
language plpgsql
set search_path = public
as $$
begin
    update public.jobs
       set status = case when attempts >= 3 then 'failed' else 'pending' end,
           error = case when attempts >= 3 then 'worker stopped answering (3 attempts used)'
                        else error end,
           locked_at = null
     where status = 'running'
       and locked_at < now() - interval '15 minutes';

    return query
    with next_job as (
        select id from public.jobs
         where status = 'pending'
         order by created_at
         limit 1
         for update skip locked
    )
    update public.jobs j
       set status = 'running',
           locked_at = now(),
           attempts = j.attempts + 1,
           error = null
      from next_job
     where j.id = next_job.id
    returning j.*;
end;
$$;

revoke all on function public.claim_job() from public, anon, authenticated;
grant execute on function public.claim_job() to service_role;

-- Private storage for input images, generated images and clips. Not public: the server
-- reads and writes with the secret key.
insert into storage.buckets (id, name, public)
values ('assets', 'assets', false)
on conflict (id) do update set public = false;
