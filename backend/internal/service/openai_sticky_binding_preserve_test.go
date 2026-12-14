//go:build unit

package service

import (
	"context"
	"testing"
	"time"

	"github.com/Wei-Shaw/sub2api/internal/config"
	"github.com/stretchr/testify/require"
)

func newStickyPreserveTestService(accounts []Account, cache *schedulerTestGatewayCache) *OpenAIGatewayService {
	return &OpenAIGatewayService{
		accountRepo:        schedulerTestOpenAIAccountRepo{accounts: accounts},
		cache:              cache,
		cfg:                &config.Config{},
		rateLimitService:   newOpenAIAdvancedSchedulerRateLimitService("true"),
		concurrencyService: NewConcurrencyService(schedulerTestConcurrencyCache{}),
	}
}

func stickyPreserveTestAccount(id int64, groupID int64, priority int) Account {
	return Account{ID: id, Platform: PlatformOpenAI, Type: AccountTypeOAuth, Status: StatusActive, Schedulable: true, Concurrency: 1, Priority: priority, GroupIDs: []int64{groupID}}
}

func requireStickyBindingKeptAfterAdmission(t *testing.T, svc *OpenAIGatewayService, cache *schedulerTestGatewayCache, groupID int64, sessionHash string, selection *AccountSelectionResult, boundID int64) {
	t.Helper()
	require.True(t, selection.preserveStickyBinding)
	admissionCtx := ContextWithSelectionProfitGate(context.Background(), selection)
	require.NoError(t, svc.BindStickySessionAfterProfitAdmission(admissionCtx, &groupID, sessionHash, selection.Account.ID))
	require.Equal(t, boundID, cache.sessionBindings["openai:"+sessionHash], "the session must stay bound to its account")
}

func TestOpenAIStickyBinding_RateLimitedStickyAccountKeepsBinding(t *testing.T) {
	groupID := int64(20501)
	resetAt := time.Now().Add(5 * time.Second)
	sticky := stickyPreserveTestAccount(40501, groupID, 0)
	sticky.RateLimitResetAt = &resetAt
	backup := stickyPreserveTestAccount(40502, groupID, 5)
	cache := &schedulerTestGatewayCache{sessionBindings: map[string]int64{"openai:session_rate_limited": sticky.ID}}
	svc := newStickyPreserveTestService([]Account{sticky, backup}, cache)

	selection, decision, err := svc.SelectAccountWithScheduler(context.Background(), &groupID, "", "session_rate_limited", "gpt-5.1", nil, OpenAIUpstreamTransportAny, false)

	require.NoError(t, err)
	require.NotNil(t, selection)
	require.Equal(t, backup.ID, selection.Account.ID)
	require.Equal(t, openAIAccountScheduleLayerLoadBalance, decision.Layer)
	require.Equal(t, sticky.ID, cache.sessionBindings["openai:session_rate_limited"])
	requireStickyBindingKeptAfterAdmission(t, svc, cache, groupID, "session_rate_limited", selection, sticky.ID)
}

func TestOpenAIStickyBinding_StaleCachedStickyAccountKeepsBinding(t *testing.T) {
	groupID := int64(20502)
	resetAt := time.Now().Add(5 * time.Second)
	staleSticky := stickyPreserveTestAccount(40511, groupID, 0)
	staleBackup := stickyPreserveTestAccount(40512, groupID, 5)
	freshSticky := staleSticky
	freshSticky.RateLimitResetAt = &resetAt
	freshBackup := staleBackup
	cache := &schedulerTestGatewayCache{sessionBindings: map[string]int64{"openai:session_stale_cache": staleSticky.ID}}
	svc := newStickyPreserveTestService([]Account{freshSticky, freshBackup}, cache)
	svc.schedulerSnapshot = &SchedulerSnapshotService{cache: &openAISnapshotCacheStub{
		snapshotAccounts: []*Account{&staleSticky, &staleBackup},
		accountsByID:     map[int64]*Account{staleSticky.ID: &staleSticky, staleBackup.ID: &staleBackup},
	}}

	selection, _, err := svc.SelectAccountWithScheduler(context.Background(), &groupID, "", "session_stale_cache", "gpt-5.1", nil, OpenAIUpstreamTransportAny, false)

	require.NoError(t, err)
	require.NotNil(t, selection)
	require.Equal(t, staleBackup.ID, selection.Account.ID)
	require.Equal(t, staleSticky.ID, cache.sessionBindings["openai:session_stale_cache"])
	requireStickyBindingKeptAfterAdmission(t, svc, cache, groupID, "session_stale_cache", selection, staleSticky.ID)
}

func TestOpenAIStickyBinding_FailoverAwayFromStickyAccountKeepsBinding(t *testing.T) {
	groupID := int64(20503)
	sticky := stickyPreserveTestAccount(40521, groupID, 0)
	backup := stickyPreserveTestAccount(40522, groupID, 5)
	cache := &schedulerTestGatewayCache{sessionBindings: map[string]int64{"openai:session_failover": sticky.ID}}
	svc := newStickyPreserveTestService([]Account{sticky, backup}, cache)
	failed := map[int64]struct{}{sticky.ID: {}}

	selection, _, err := svc.SelectAccountWithScheduler(context.Background(), &groupID, "", "session_failover", "gpt-5.1", failed, OpenAIUpstreamTransportAny, false)

	require.NoError(t, err)
	require.NotNil(t, selection)
	require.Equal(t, backup.ID, selection.Account.ID)
	require.Equal(t, sticky.ID, cache.sessionBindings["openai:session_failover"])
	requireStickyBindingKeptAfterAdmission(t, svc, cache, groupID, "session_failover", selection, sticky.ID)
}

func TestOpenAIStickyBinding_SessionReturnsAfterCooldown(t *testing.T) {
	groupID := int64(20504)
	resetAt := time.Now().Add(-time.Second)
	sticky := stickyPreserveTestAccount(40531, groupID, 5)
	sticky.RateLimitResetAt = &resetAt
	other := stickyPreserveTestAccount(40532, groupID, 0)
	cache := &schedulerTestGatewayCache{sessionBindings: map[string]int64{"openai:session_returns": sticky.ID}}
	svc := newStickyPreserveTestService([]Account{sticky, other}, cache)

	selection, decision, err := svc.SelectAccountWithScheduler(context.Background(), &groupID, "", "session_returns", "gpt-5.1", nil, OpenAIUpstreamTransportAny, false)

	require.NoError(t, err)
	require.NotNil(t, selection)
	require.Equal(t, sticky.ID, selection.Account.ID)
	require.Equal(t, openAIAccountScheduleLayerSessionSticky, decision.Layer)
	require.False(t, selection.preserveStickyBinding)
}

func TestOpenAIStickyBinding_DisabledStickyAccountStillMovesBinding(t *testing.T) {
	groupID := int64(20505)
	sticky := stickyPreserveTestAccount(40541, groupID, 0)
	sticky.Schedulable = false
	backup := stickyPreserveTestAccount(40542, groupID, 5)
	cache := &schedulerTestGatewayCache{sessionBindings: map[string]int64{"openai:session_disabled": sticky.ID}}
	svc := newStickyPreserveTestService([]Account{sticky, backup}, cache)

	selection, _, err := svc.SelectAccountWithScheduler(context.Background(), &groupID, "", "session_disabled", "gpt-5.1", nil, OpenAIUpstreamTransportAny, false)

	require.NoError(t, err)
	require.NotNil(t, selection)
	require.Equal(t, backup.ID, selection.Account.ID)
	require.False(t, selection.preserveStickyBinding)
	require.Equal(t, backup.ID, cache.sessionBindings["openai:session_disabled"], "an account taken out of scheduling by the admin loses the session")
}
