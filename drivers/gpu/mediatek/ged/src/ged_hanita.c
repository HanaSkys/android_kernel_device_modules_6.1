// SPDX-License-Identifier: GPL-2.0
/*
 * Hanita FPS Engine - kernel side (/dev/hanita_pacer)
 *
 * SPDX-FileCopyrightText: 2026 HanaSkys
 *
 * Lets one userspace client (hanitad) add its own frequency floors and
 * ceilings while a game runs:
 *   CPU: one FREQ_QOS_MIN and one FREQ_QOS_MAX request per cpufreq policy.
 *        They are aggregated by the kernel with everybody else's requests
 *        (PowerHAL, thermal), so nothing is overwritten.
 *   GPU: an extra floor/ceiling folded into GED's FPSGO limiter together with
 *        PowerHAL's custom boost/upbound. Thermal and battery limiters keep a
 *        higher priority in gpuppm.
 *
 * Only one writer at a time. Every request only lives while that writer keeps
 * the device open: when it closes it or dies, all of them are dropped and the
 * system is back to stock. Read-only opens (state) are always allowed.
 *
 * Touch boost (v2): while the writer holds CPU ceilings, a finger landing on
 * the touchscreen lifts them for a short time so the game answers the touch
 * at full speed, then they come back. The input handler only queues work;
 * nothing sleeps in the input path.
 *
 * Render boost (v3): MediaTek's FPSGO never sees the frames of a game on an
 * AOSP framework (its BufferQueue hooks are missing), so it never boosts the
 * render threads. Here the writer names the game ("render <tgid> <pct>") and,
 * every RB_PERIOD_MS, the threads of that game that used the most CPU in the
 * last window (at most RB_MAX, each above RB_MIN_SHARE of one CPU) get a
 * uclamp.min of <pct>: the scheduler places them on the big cores and ramps the
 * clock for them at once. It is a floor for those threads only; the FPS
 * Engine's ceilings still cap the clocks. Threads that stop being heavy, and
 * all of them when the device closes, go back to the default clamp.
 *
 * Protocol (one command per write, text):
 *   cpu <cpu> <min_khz> <max_khz>   0 = no request for that bound
 *   gpu <floor_idx> <ceil_idx>      OPP index (0 = fastest), -1 = no request
 *   touch <ms>                      touch boost length, 0 = off (max 300)
 *   render <tgid> <pct>             render boost for that process, pct 0 = off (max 80)
 *   reset                           drop every request
 * read() returns the current state.
 */

#include <linux/cpu.h>
#include <linux/cpufreq.h>
#include <linux/fs.h>
#include <linux/input.h>
#include <linux/kernel.h>
#include <linux/miscdevice.h>
#include <linux/module.h>
#include <linux/mutex.h>
#include <linux/pid.h>
#include <linux/pm_qos.h>
#include <linux/sched.h>
#include <linux/sched/signal.h>
#include <linux/sched/task.h>
#include <linux/slab.h>
#include <uapi/linux/sched/types.h>
#include <linux/uaccess.h>
#include <linux/workqueue.h>

#include "ged_base.h"
#include "ged_dvfs.h"
#include "ged_hanita.h"
#if defined(CONFIG_MTK_GPUFREQ_V2)
#include <ged_gpufreq_v2.h>
#else
#include <ged_gpufreq_v1.h>
#endif

#define HANITA_PACER_VERSION	3
#define HANITA_MAX_POLICIES	4
/* A ceiling never goes below this (or the cluster minimum), so the UI stays usable. */
#define HANITA_CPU_CEIL_MIN_KHZ	1000000U
#define HANITA_CMD_MAX		64
#define HANITA_STATE_MAX	1024
#define HANITA_TOUCH_MAX_MS	300
#define HANITA_RB_MAX		3	/* threads boosted at once */
#define HANITA_RB_PERIOD_MS	500
#define HANITA_RB_MIN_SHARE	20	/* % of one CPU in a window to count as heavy */
#define HANITA_RB_TRACK		256	/* threads looked at per process */
#define HANITA_RB_MAX_PCT	80

struct hanita_policy {
	struct cpufreq_policy *policy;
	struct freq_qos_request min_req;
	struct freq_qos_request max_req;
	unsigned int req_min;	/* kHz, 0 = none */
	unsigned int req_max;	/* kHz, 0 = none */
};

static DEFINE_MUTEX(hanita_lock);
static bool hanita_open;
static struct hanita_policy hanita_pol[HANITA_MAX_POLICIES];
static int hanita_gpu_floor = -1;
static int hanita_gpu_ceil = -1;

/* Touch boost. touch_ms and has_ceiling are read from the input path. */
static unsigned int hanita_touch_ms;
static bool hanita_has_ceiling;
static bool hanita_boosted;		/* hanita_lock */
static unsigned long hanita_boosts;	/* hanita_lock */
static void hanita_boost_fn(struct work_struct *work);
static void hanita_unboost_fn(struct work_struct *work);
static DECLARE_WORK(hanita_boost_work, hanita_boost_fn);
static DECLARE_DELAYED_WORK(hanita_unboost_work, hanita_unboost_fn);

/* Render boost state, all under hanita_lock. */
struct hanita_rb_sample {
	pid_t tid;
	u64 runtime;	/* ns */
};
static pid_t hanita_rb_tgid;
static unsigned int hanita_rb_pct;
static struct task_struct *hanita_rb_task[HANITA_RB_MAX];	/* referenced */
static struct hanita_rb_sample *hanita_rb_prev;
static int hanita_rb_prev_n;
static unsigned long hanita_rb_changes;
static void hanita_rb_fn(struct work_struct *work);
static DECLARE_DELAYED_WORK(hanita_rb_work, hanita_rb_fn);

/* Applies a policy's ceiling: none while a touch boost is running. */
static int hanita_apply_max_locked(struct hanita_policy *hp)
{
	return freq_qos_update_request(&hp->max_req,
		(hp->req_max && !hanita_boosted) ? hp->req_max : FREQ_QOS_MAX_DEFAULT_VALUE);
}

static void hanita_update_has_ceiling_locked(void)
{
	bool any = false;
	int i;

	for (i = 0; i < HANITA_MAX_POLICIES; i++)
		if (hanita_pol[i].policy && hanita_pol[i].req_max)
			any = true;
	WRITE_ONCE(hanita_has_ceiling, any);
}

static void hanita_set_boost_locked(bool on)
{
	int i;

	if (hanita_boosted == on)
		return;
	hanita_boosted = on;
	if (on)
		hanita_boosts++;
	for (i = 0; i < HANITA_MAX_POLICIES; i++)
		if (hanita_pol[i].policy)
			hanita_apply_max_locked(&hanita_pol[i]);
}

static void hanita_boost_fn(struct work_struct *work)
{
	unsigned int ms = READ_ONCE(hanita_touch_ms);

	if (!ms)
		return;
	mutex_lock(&hanita_lock);
	if (hanita_has_ceiling)
		hanita_set_boost_locked(true);
	mutex_unlock(&hanita_lock);
	/* Always end it, even if the end was queued before this ran. */
	mod_delayed_work(system_highpri_wq, &hanita_unboost_work, msecs_to_jiffies(ms));
}

static void hanita_unboost_fn(struct work_struct *work)
{
	mutex_lock(&hanita_lock);
	hanita_set_boost_locked(false);
	mutex_unlock(&hanita_lock);
}

static void hanita_input_event(struct input_handle *handle, unsigned int type,
			       unsigned int code, int value)
{
	unsigned int ms = READ_ONCE(hanita_touch_ms);
	bool down = (type == EV_KEY && code == BTN_TOUCH && value == 1) ||
		    (type == EV_ABS && code == ABS_MT_TRACKING_ID && value >= 0);

	if (!down || !ms || !READ_ONCE(hanita_has_ceiling))
		return;
	queue_work(system_highpri_wq, &hanita_boost_work);
	mod_delayed_work(system_highpri_wq, &hanita_unboost_work, msecs_to_jiffies(ms));
}

static int hanita_input_connect(struct input_handler *handler, struct input_dev *dev,
				const struct input_device_id *id)
{
	struct input_handle *handle;
	int err;

	handle = kzalloc(sizeof(*handle), GFP_KERNEL);
	if (!handle)
		return -ENOMEM;
	handle->dev = dev;
	handle->handler = handler;
	handle->name = "hanita_pacer";

	err = input_register_handle(handle);
	if (err)
		goto err_free;
	err = input_open_device(handle);
	if (err)
		goto err_unregister;
	return 0;

err_unregister:
	input_unregister_handle(handle);
err_free:
	kfree(handle);
	return err;
}

static void hanita_input_disconnect(struct input_handle *handle)
{
	input_close_device(handle);
	input_unregister_handle(handle);
	kfree(handle);
}

/* Touchscreens: absolute multi-touch positions. */
static const struct input_device_id hanita_input_ids[] = {
	{
		.flags = INPUT_DEVICE_ID_MATCH_EVBIT | INPUT_DEVICE_ID_MATCH_ABSBIT,
		.evbit = { BIT_MASK(EV_ABS) },
		.absbit = { [BIT_WORD(ABS_MT_POSITION_X)] = BIT_MASK(ABS_MT_POSITION_X) },
	},
	{ },
};

static struct input_handler hanita_input_handler = {
	.event = hanita_input_event,
	.connect = hanita_input_connect,
	.disconnect = hanita_input_disconnect,
	.name = "hanita_pacer",
	.id_table = hanita_input_ids,
};
static bool hanita_input_registered;

/* Finds (or starts tracking) the policy of @cpu. Called with hanita_lock held. */
static struct hanita_policy *hanita_get_policy(unsigned int cpu)
{
	struct cpufreq_policy *policy;
	int i, free_slot = -1, ret;

	if (cpu >= nr_cpu_ids)
		return ERR_PTR(-EINVAL);

	for (i = 0; i < HANITA_MAX_POLICIES; i++) {
		if (!hanita_pol[i].policy) {
			if (free_slot < 0)
				free_slot = i;
			continue;
		}
		if (cpumask_test_cpu(cpu, hanita_pol[i].policy->related_cpus))
			return &hanita_pol[i];
	}
	if (free_slot < 0)
		return ERR_PTR(-ENOSPC);

	policy = cpufreq_cpu_get(cpu);
	if (!policy)
		return ERR_PTR(-ENODEV);

	ret = freq_qos_add_request(&policy->constraints, &hanita_pol[free_slot].min_req,
				   FREQ_QOS_MIN, FREQ_QOS_MIN_DEFAULT_VALUE);
	if (ret < 0)
		goto put;
	ret = freq_qos_add_request(&policy->constraints, &hanita_pol[free_slot].max_req,
				   FREQ_QOS_MAX, FREQ_QOS_MAX_DEFAULT_VALUE);
	if (ret < 0) {
		freq_qos_remove_request(&hanita_pol[free_slot].min_req);
		goto put;
	}
	hanita_pol[free_slot].policy = policy;
	hanita_pol[free_slot].req_min = 0;
	hanita_pol[free_slot].req_max = 0;
	return &hanita_pol[free_slot];
put:
	cpufreq_cpu_put(policy);
	return ERR_PTR(ret);
}

static int hanita_set_cpu(unsigned int cpu, unsigned int min_khz, unsigned int max_khz)
{
	struct hanita_policy *hp = hanita_get_policy(cpu);
	unsigned int hw_min, hw_max;
	int ret;

	if (IS_ERR(hp))
		return PTR_ERR(hp);

	hw_min = hp->policy->cpuinfo.min_freq;
	hw_max = hp->policy->cpuinfo.max_freq;

	if (min_khz)
		min_khz = min(min_khz, hw_max);
	if (max_khz)
		max_khz = clamp(max_khz, max(hw_min, HANITA_CPU_CEIL_MIN_KHZ), hw_max);
	/* Our own ceiling wins over our own floor. */
	if (min_khz && max_khz && min_khz > max_khz)
		min_khz = max_khz;

	hp->req_max = max_khz;
	ret = hanita_apply_max_locked(hp);
	if (ret < 0)
		return ret;
	ret = freq_qos_update_request(&hp->min_req,
				      min_khz ? min_khz : FREQ_QOS_MIN_DEFAULT_VALUE);
	if (ret < 0)
		return ret;

	hp->req_min = min_khz;
	hanita_update_has_ceiling_locked();
	return 0;
}

static int hanita_set_gpu(int floor_idx, int ceil_idx)
{
#ifdef ENABLE_COMMON_DVFS
	int min_idx = ged_get_min_oppidx_real();

	floor_idx = floor_idx < 0 ? -1 : min(floor_idx, min_idx);
	ceil_idx = ceil_idx < 0 ? -1 : min(ceil_idx, min_idx);
	ged_dvfs_hanita_set_gpu_limits(floor_idx, ceil_idx);
	hanita_gpu_floor = floor_idx;
	hanita_gpu_ceil = ceil_idx;
	return 0;
#else
	return -EOPNOTSUPP;
#endif
}

/* --- Render boost --------------------------------------------------------------------- */

/*
 * pct 0 = back to the default clamp. Only the clamp changes: sched_setattr_nocheck
 * does not translate KEEP_POLICY like the syscall does, so the current policy is
 * passed as SETPARAM (-1) and the current priority/nice are filled in for its
 * checks; KEEP_PARAMS then leaves them untouched.
 */
static void hanita_rb_clamp(struct task_struct *p, unsigned int pct)
{
	struct sched_attr attr = {
		.size = sizeof(attr),
		.sched_policy = (u32)-1,
		.sched_flags = SCHED_FLAG_KEEP_ALL | SCHED_FLAG_UTIL_CLAMP_MIN,
		.sched_nice = task_nice(p),
		.sched_priority = p->rt_priority,
		.sched_util_min = pct ? (u32)(SCHED_CAPACITY_SCALE * pct / 100) : (u32)-1,
	};
	int ret = sched_setattr_nocheck(p, &attr);

	if (ret && ret != -ESRCH)
		GED_LOGE("hanita_pacer: uclamp %u on %d failed (%d)", pct, task_pid_nr(p), ret);
}

static bool hanita_rb_is_boosted(pid_t tid)
{
	int i;

	for (i = 0; i < HANITA_RB_MAX; i++)
		if (hanita_rb_task[i] && task_pid_nr(hanita_rb_task[i]) == tid)
			return true;
	return false;
}

/* Every boosted thread back to default. Called with hanita_lock held. */
static void hanita_rb_clear_locked(void)
{
	int i;

	for (i = 0; i < HANITA_RB_MAX; i++) {
		if (!hanita_rb_task[i])
			continue;
		hanita_rb_clamp(hanita_rb_task[i], 0);
		put_task_struct(hanita_rb_task[i]);
		hanita_rb_task[i] = NULL;
	}
	hanita_rb_prev_n = 0;
}

static void hanita_rb_fn(struct work_struct *work)
{
	struct hanita_rb_sample *cur;
	struct task_struct *leader, *t, *pick[HANITA_RB_MAX] = { NULL };
	u64 delta[HANITA_RB_MAX] = { 0 };
	const u64 heavy = (u64)HANITA_RB_PERIOD_MS * NSEC_PER_MSEC * HANITA_RB_MIN_SHARE / 100;
	struct pid *pid;
	int n = 0, i, j;

	cur = kmalloc_array(HANITA_RB_TRACK, sizeof(*cur), GFP_KERNEL);
	if (!cur)
		goto again;

	mutex_lock(&hanita_lock);
	if (!hanita_rb_tgid || !hanita_rb_pct) {
		mutex_unlock(&hanita_lock);
		kfree(cur);
		return;
	}

	pid = find_get_pid(hanita_rb_tgid);
	leader = pid ? get_pid_task(pid, PIDTYPE_PID) : NULL;
	put_pid(pid);
	if (!leader) {
		/* The game is gone: nothing to boost until it is named again. */
		hanita_rb_clear_locked();
		hanita_rb_tgid = 0;
		mutex_unlock(&hanita_lock);
		kfree(cur);
		return;
	}

	/* Runtime of each thread now, and the heaviest ones since the last look. */
	rcu_read_lock();
	for_each_thread(leader, t) {
		u64 rt = t->se.sum_exec_runtime, d = 0;
		int k;

		if (n >= HANITA_RB_TRACK)
			break;
		cur[n].tid = t->pid;
		cur[n].runtime = rt;
		n++;
		for (k = 0; k < hanita_rb_prev_n; k++) {
			if (hanita_rb_prev[k].tid == t->pid) {
				d = rt - hanita_rb_prev[k].runtime;
				break;
			}
		}
		/* Already boosted threads only need half the share to keep it (no flapping). */
		if (d < (hanita_rb_is_boosted(t->pid) ? heavy / 2 : heavy))
			continue;
		for (k = 0; k < HANITA_RB_MAX; k++) {
			if (d > delta[k]) {
				for (j = HANITA_RB_MAX - 1; j > k; j--) {
					delta[j] = delta[j - 1];
					pick[j] = pick[j - 1];
				}
				delta[k] = d;
				pick[k] = t;
				break;
			}
		}
	}
	for (i = 0; i < HANITA_RB_MAX; i++)
		if (pick[i])
			get_task_struct(pick[i]);
	rcu_read_unlock();
	put_task_struct(leader);

	kfree(hanita_rb_prev);
	hanita_rb_prev = cur;
	hanita_rb_prev_n = n;

	/* Drop the ones no longer picked, then boost the new picks. */
	for (i = 0; i < HANITA_RB_MAX; i++) {
		bool keep = false;

		if (!hanita_rb_task[i])
			continue;
		for (j = 0; j < HANITA_RB_MAX; j++)
			keep |= pick[j] == hanita_rb_task[i];
		if (keep)
			continue;
		hanita_rb_clamp(hanita_rb_task[i], 0);
		put_task_struct(hanita_rb_task[i]);
		hanita_rb_task[i] = NULL;
		hanita_rb_changes++;
	}
	for (j = 0; j < HANITA_RB_MAX; j++) {
		bool have = false;

		if (!pick[j])
			continue;
		for (i = 0; i < HANITA_RB_MAX; i++)
			have |= hanita_rb_task[i] == pick[j];
		if (have) {
			put_task_struct(pick[j]);	/* already holds a reference */
			continue;
		}
		for (i = 0; i < HANITA_RB_MAX && hanita_rb_task[i]; i++)
			;
		if (i == HANITA_RB_MAX) {	/* cannot happen: one slot per pick */
			put_task_struct(pick[j]);
			continue;
		}
		hanita_rb_clamp(pick[j], hanita_rb_pct);
		hanita_rb_task[i] = pick[j];
		hanita_rb_changes++;
	}
	mutex_unlock(&hanita_lock);
again:
	schedule_delayed_work(&hanita_rb_work, msecs_to_jiffies(HANITA_RB_PERIOD_MS));
}

static int hanita_rb_set_locked(pid_t tgid, unsigned int pct)
{
	if (tgid < 0)
		return -EINVAL;
	pct = min(pct, (unsigned int)HANITA_RB_MAX_PCT);
	if (tgid != hanita_rb_tgid || !pct)
		hanita_rb_clear_locked();
	else if (pct != hanita_rb_pct) {
		int i;

		for (i = 0; i < HANITA_RB_MAX; i++)
			if (hanita_rb_task[i])
				hanita_rb_clamp(hanita_rb_task[i], pct);
	}
	hanita_rb_tgid = pct ? tgid : 0;
	hanita_rb_pct = pct;
	if (hanita_rb_tgid)
		mod_delayed_work(system_wq, &hanita_rb_work, msecs_to_jiffies(HANITA_RB_PERIOD_MS));
	return 0;
}

/* Drops every request. Called with hanita_lock held. */
static void hanita_reset_locked(bool release_policies)
{
	int i;

	for (i = 0; i < HANITA_MAX_POLICIES; i++) {
		struct hanita_policy *hp = &hanita_pol[i];

		if (!hp->policy)
			continue;
		if (release_policies) {
			freq_qos_remove_request(&hp->max_req);
			freq_qos_remove_request(&hp->min_req);
			cpufreq_cpu_put(hp->policy);
			hp->policy = NULL;
		} else {
			freq_qos_update_request(&hp->max_req, FREQ_QOS_MAX_DEFAULT_VALUE);
			freq_qos_update_request(&hp->min_req, FREQ_QOS_MIN_DEFAULT_VALUE);
		}
		hp->req_min = 0;
		hp->req_max = 0;
	}
	if (hanita_gpu_floor >= 0 || hanita_gpu_ceil >= 0)
		hanita_set_gpu(-1, -1);
	WRITE_ONCE(hanita_touch_ms, 0);
	hanita_boosted = false;
	hanita_update_has_ceiling_locked();
	/* The work sees tgid 0 and stops on its own (it takes this lock, so no sync cancel here). */
	hanita_rb_clear_locked();
	hanita_rb_tgid = 0;
	hanita_rb_pct = 0;
}

static int hanita_pacer_open(struct inode *inode, struct file *file)
{
	int ret = 0;

	if (!(file->f_mode & FMODE_WRITE))
		return 0;

	mutex_lock(&hanita_lock);
	if (hanita_open)
		ret = -EBUSY;
	else
		hanita_open = true;
	mutex_unlock(&hanita_lock);
	return ret;
}

static int hanita_pacer_release(struct inode *inode, struct file *file)
{
	if (!(file->f_mode & FMODE_WRITE))
		return 0;

	/* Stop touch boosts first: their work takes hanita_lock. */
	WRITE_ONCE(hanita_touch_ms, 0);
	cancel_work_sync(&hanita_boost_work);
	cancel_delayed_work_sync(&hanita_unboost_work);
	/* Render boost: stop the work first, it takes hanita_lock. */
	mutex_lock(&hanita_lock);
	hanita_rb_tgid = 0;
	mutex_unlock(&hanita_lock);
	cancel_delayed_work_sync(&hanita_rb_work);

	mutex_lock(&hanita_lock);
	hanita_reset_locked(true);
	hanita_open = false;
	mutex_unlock(&hanita_lock);
	return 0;
}

static ssize_t hanita_pacer_write(struct file *file, const char __user *ubuf,
				  size_t count, loff_t *ppos)
{
	char cmd[HANITA_CMD_MAX];
	unsigned int cpu, min_khz, max_khz;
	int floor_idx, ceil_idx, ret;
	unsigned int ms, pct;
	int tgid;

	if (count == 0 || count >= sizeof(cmd))
		return -EINVAL;
	if (copy_from_user(cmd, ubuf, count))
		return -EFAULT;
	cmd[count] = '\0';

	mutex_lock(&hanita_lock);
	if (sscanf(cmd, "cpu %u %u %u", &cpu, &min_khz, &max_khz) == 3)
		ret = hanita_set_cpu(cpu, min_khz, max_khz);
	else if (sscanf(cmd, "gpu %d %d", &floor_idx, &ceil_idx) == 2)
		ret = hanita_set_gpu(floor_idx, ceil_idx);
	else if (sscanf(cmd, "touch %u", &ms) == 1) {
		WRITE_ONCE(hanita_touch_ms, min(ms, (unsigned int)HANITA_TOUCH_MAX_MS));
		if (!ms)
			hanita_set_boost_locked(false);
		ret = 0;
	}
	else if (sscanf(cmd, "render %d %u", &tgid, &pct) == 2)
		ret = hanita_rb_set_locked(tgid, pct);
	else if (!strncmp(cmd, "reset", 5)) {
		hanita_reset_locked(false);
		ret = 0;
	} else
		ret = -EINVAL;
	mutex_unlock(&hanita_lock);

	return ret < 0 ? ret : count;
}

static ssize_t hanita_pacer_read(struct file *file, char __user *ubuf,
				 size_t count, loff_t *ppos)
{
	char *buf;
	int len = 0, i;
	ssize_t ret;

	buf = kzalloc(HANITA_STATE_MAX, GFP_KERNEL);
	if (!buf)
		return -ENOMEM;

	mutex_lock(&hanita_lock);
	len += scnprintf(buf + len, HANITA_STATE_MAX - len, "hanita_pacer v%d\n",
			 HANITA_PACER_VERSION);
	for (i = 0; i < HANITA_MAX_POLICIES; i++) {
		struct hanita_policy *hp = &hanita_pol[i];

		if (!hp->policy)
			continue;
		len += scnprintf(buf + len, HANITA_STATE_MAX - len,
			"cpu%u cpus=%*pbl cur=%u min=%u max=%u req_min=%u req_max=%u\n",
			hp->policy->cpu, cpumask_pr_args(hp->policy->related_cpus),
			hp->policy->cur, hp->policy->min, hp->policy->max,
			hp->req_min, hp->req_max);
	}
	len += scnprintf(buf + len, HANITA_STATE_MAX - len,
		"gpu cur_idx=%d opp_num=%d req_floor=%d req_ceil=%d\n",
		ged_get_cur_oppidx(), ged_get_min_oppidx_real() + 1,
		hanita_gpu_floor, hanita_gpu_ceil);
	len += scnprintf(buf + len, HANITA_STATE_MAX - len,
		"touch ms=%u boosted=%d boosts=%lu input=%d\n",
		READ_ONCE(hanita_touch_ms), hanita_boosted, hanita_boosts,
		hanita_input_registered);
	len += scnprintf(buf + len, HANITA_STATE_MAX - len, "render tgid=%d pct=%u changes=%lu threads=",
		hanita_rb_tgid, hanita_rb_pct, hanita_rb_changes);
	for (i = 0; i < HANITA_RB_MAX; i++)
		if (hanita_rb_task[i])
			len += scnprintf(buf + len, HANITA_STATE_MAX - len, "%d:%s ",
				task_pid_nr(hanita_rb_task[i]), hanita_rb_task[i]->comm);
	len += scnprintf(buf + len, HANITA_STATE_MAX - len, "\n");
	mutex_unlock(&hanita_lock);

	ret = simple_read_from_buffer(ubuf, count, ppos, buf, len);
	kfree(buf);
	return ret;
}

static const struct file_operations hanita_pacer_fops = {
	.owner = THIS_MODULE,
	.open = hanita_pacer_open,
	.release = hanita_pacer_release,
	.read = hanita_pacer_read,
	.write = hanita_pacer_write,
	.llseek = noop_llseek,
};

static struct miscdevice hanita_pacer_dev = {
	.minor = MISC_DYNAMIC_MINOR,
	.name = "hanita_pacer",
	.fops = &hanita_pacer_fops,
	.mode = 0600,
};

static bool hanita_registered;

/* Never fails GED: without the device the system simply runs stock. */
void ged_hanita_init(void)
{
	int ret = misc_register(&hanita_pacer_dev);

	if (ret) {
		GED_LOGE("hanita_pacer: register failed (%d), FPS Engine disabled", ret);
		return;
	}
	hanita_registered = true;

	/* Touch boost is optional: without it the pacer still works. */
	ret = input_register_handler(&hanita_input_handler);
	if (ret)
		GED_LOGE("hanita_pacer: input handler failed (%d), no touch boost", ret);
	else
		hanita_input_registered = true;
	GED_LOGI("hanita_pacer: v%d ready", HANITA_PACER_VERSION);
}

void ged_hanita_exit(void)
{
	if (!hanita_registered)
		return;
	misc_deregister(&hanita_pacer_dev);
	hanita_registered = false;
	if (hanita_input_registered) {
		input_unregister_handler(&hanita_input_handler);
		hanita_input_registered = false;
	}
	WRITE_ONCE(hanita_touch_ms, 0);
	cancel_work_sync(&hanita_boost_work);
	cancel_delayed_work_sync(&hanita_unboost_work);
	mutex_lock(&hanita_lock);
	hanita_rb_tgid = 0;
	mutex_unlock(&hanita_lock);
	cancel_delayed_work_sync(&hanita_rb_work);
	mutex_lock(&hanita_lock);
	hanita_rb_clear_locked();
	mutex_unlock(&hanita_lock);
	kfree(hanita_rb_prev);
	hanita_rb_prev = NULL;
}
