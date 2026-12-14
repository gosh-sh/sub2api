package service

import (
	"context"
	"time"
)

type openAIPreservedStickyBindingCtxKey struct{}

// withOpenAIStickyBindingPreserved marks whether the selected account only
// serves this request while the session stays bound to another account. When
// set, binds after admission are skipped, so the session returns to its account
// once that account is schedulable again.
func withOpenAIStickyBindingPreserved(ctx context.Context, preserved bool) context.Context {
	if ctx == nil || openAIStickyBindingPreserved(ctx) == preserved {
		return ctx
	}
	return context.WithValue(ctx, openAIPreservedStickyBindingCtxKey{}, preserved)
}

func openAIStickyBindingPreserved(ctx context.Context) bool {
	if ctx == nil {
		return false
	}
	preserved, _ := ctx.Value(openAIPreservedStickyBindingCtxKey{}).(bool)
	return preserved
}

// openAIStickyAccountTemporarilyBlocked reports a sticky account that is
// enabled but out of scheduling until its 429 cooldown ends
// (rate_limit_reset_at). The in-process block counts only while this stored
// cooldown is active, so the stored field is the one to check. The session keeps
// its binding to such an account; the request is served elsewhere.
func (s *defaultOpenAIAccountScheduler) openAIStickyAccountTemporarilyBlocked(account *Account) bool {
	if s == nil || account == nil || !account.IsActive() || !account.Schedulable {
		return false
	}
	return account.RateLimitResetAt != nil && time.Now().Before(*account.RateLimitResetAt)
}

// openAIStickyAccountTemporarilyBlockedInDB repeats the check on the stored
// account, for a sticky account whose cached copy did not show the cooldown yet.
func (s *defaultOpenAIAccountScheduler) openAIStickyAccountTemporarilyBlockedInDB(ctx context.Context, accountID int64) bool {
	if s == nil || s.service == nil || s.service.accountRepo == nil || accountID <= 0 {
		return false
	}
	latest, err := s.service.accountRepo.GetByID(ctx, accountID)
	if err != nil {
		return false
	}
	return s.openAIStickyAccountTemporarilyBlocked(latest)
}
