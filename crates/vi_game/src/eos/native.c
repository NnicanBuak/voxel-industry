#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include <errno.h>
#include <stdatomic.h>
#include <time.h>
#endif
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "eos_sdk.h"
#include "eos_connect.h"
#include "eos_lobby.h"
#include "eos_p2p.h"

// The SDK lifetime is process-wide; each worker platform can be replaced independently.
// States: 0 uninitialized, 1 initializing, 2 initialized, 3 permanently shut down.
#if defined(_WIN32)
static volatile LONG sdk_state = 0;
static int32_t sdk_compare_exchange(int32_t expected, int32_t desired) {
    return (int32_t)InterlockedCompareExchange(&sdk_state, desired, expected);
}
static void sdk_store(int32_t value) {
    InterlockedExchange(&sdk_state, value);
}
static int32_t monotonic_millis(uint64_t *output) {
    *output = (uint64_t)GetTickCount64();
    return 1;
}
static void wait_for_tick(void) {
    Sleep(10);
}
#else
static _Atomic int32_t sdk_state = 0;
static int32_t sdk_compare_exchange(int32_t expected, int32_t desired) {
    (void)atomic_compare_exchange_strong(&sdk_state, &expected, desired);
    return expected;
}
static void sdk_store(int32_t value) {
    atomic_store(&sdk_state, value);
}
static int32_t monotonic_millis(uint64_t *output) {
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now) != 0) return 0;
    *output = (uint64_t)now.tv_sec * UINT64_C(1000) + (uint64_t)now.tv_nsec / UINT64_C(1000000);
    return 1;
}
static void wait_for_tick(void) {
    struct timespec remaining = {0, 10000000L};
    while (nanosleep(&remaining, &remaining) != 0 && errno == EINTR) {}
}
#endif

// Keep the wrapper ABI identical on all platforms; Rust uses i32 for booleans.
enum { VI_FALSE = 0, VI_TRUE = 1 };

static const uint8_t gameplay_channel = 17;
static const uint8_t visual_channel = 18;
static const uint8_t voice_channel = 19;
static const uint8_t chat_channel = 20;

typedef struct LobbyClient {
    EOS_HPlatform platform;
    EOS_HConnect connect;
    EOS_HLobby lobby;
    EOS_HP2P p2p;
    EOS_ProductUserId user;
    EOS_P2P_SocketId socket;
    EOS_NotificationId connection_request;
    EOS_NotificationId member_status;
    char lobby_id[EOS_LOBBY_MAX_LOBBYIDOVERRIDE_LENGTH + 1];
    EOS_EResult result;
    EOS_Bool done;
    EOS_Bool timed_out;
} LobbyClient;

static void close_lobby_socket(LobbyClient *client);
static EOS_EResult write_id(EOS_ProductUserId id, char *output);
static void EOS_CALL member_status_changed(const EOS_Lobby_LobbyMemberStatusReceivedCallbackInfo *info);

static void EOS_CALL user_created(const EOS_Connect_CreateUserCallbackInfo *info) {
    LobbyClient *check = info->ClientData;
    check->user = info->LocalUserId;
    check->result = info->ResultCode;
    check->done = EOS_TRUE;
}

static void EOS_CALL logged_in(const EOS_Connect_LoginCallbackInfo *info) {
    LobbyClient *check = info->ClientData;
    if (info->ResultCode == EOS_InvalidUser) {
        EOS_Connect_CreateUserOptions options = {0};
        options.ApiVersion = EOS_CONNECT_CREATEUSER_API_LATEST;
        options.ContinuanceToken = info->ContinuanceToken;
        EOS_Connect_CreateUser(check->connect, &options, check, user_created);
        return;
    }
    check->user = info->LocalUserId;
    check->result = info->ResultCode;
    check->done = EOS_TRUE;
}

static void EOS_CALL device_created(const EOS_Connect_CreateDeviceIdCallbackInfo *info) {
    LobbyClient *check = info->ClientData;
    if (info->ResultCode != EOS_Success && info->ResultCode != EOS_DuplicateNotAllowed) {
        check->result = info->ResultCode;
        check->done = EOS_TRUE;
        return;
    }

    EOS_Connect_Credentials credentials = {0};
    credentials.ApiVersion = EOS_CONNECT_CREDENTIALS_API_LATEST;
    credentials.Type = EOS_ECT_DEVICEID_ACCESS_TOKEN;

    EOS_Connect_UserLoginInfo user = {0};
    user.ApiVersion = EOS_CONNECT_USERLOGININFO_API_LATEST;
    user.DisplayName = "Voxel Industry Guest";

    EOS_Connect_LoginOptions options = {0};
    options.ApiVersion = EOS_CONNECT_LOGIN_API_LATEST;
    options.Credentials = &credentials;
    options.UserLoginInfo = &user;
    EOS_Connect_Login(check->connect, &options, check, logged_in);
}

static const char *wait_result(LobbyClient *client) {
    uint64_t started = 0, now = 0;
    if (!monotonic_millis(&started)) {
        client->timed_out = EOS_TRUE;
        return "EOS monotonic clock unavailable";
    }
    while (!client->done) {
        if (!monotonic_millis(&now)) {
            client->timed_out = EOS_TRUE;
            return "EOS monotonic clock unavailable";
        }
        if (now - started >= UINT64_C(15000)) break;
        EOS_Platform_Tick(client->platform);
        if (!client->done) wait_for_tick();
    }
    if (!client->done) {
        client->timed_out = EOS_TRUE;
        return "EOS request timed out";
    }
    client->done = EOS_FALSE;
    return client->result == EOS_Success ? NULL : EOS_EResult_ToString(client->result);
}

void vi_eos_stop(LobbyClient *client) {
    close_lobby_socket(client);
    if (client->lobby != NULL && client->member_status != EOS_INVALID_NOTIFICATIONID) {
        EOS_Lobby_RemoveNotifyLobbyMemberStatusReceived(client->lobby, client->member_status);
    }
    EOS_Platform_Release(client->platform);
    free(client);
}

// Invoked on the EOS-owning thread after the final platform is released.
void vi_eos_shutdown(void) {
    if (sdk_compare_exchange(2, 3) == 2) {
        EOS_Shutdown();
    }
}

int32_t vi_eos_needs_reset(const LobbyClient *client) {
    return client->timed_out != EOS_FALSE;
}

const char *vi_eos_start(const char *product, const char *sandbox, const char *deployment,
                        const char *client, const char *secret, LobbyClient **output) {
    int32_t previous = sdk_compare_exchange(0, 1);
    if (previous == 0) {
        EOS_InitializeOptions initialization = {0};
        initialization.ApiVersion = EOS_INITIALIZE_API_LATEST;
        initialization.ProductName = "Voxel Industry";
        initialization.ProductVersion = "1";
        EOS_EResult result = EOS_Initialize(&initialization);
        if (result != EOS_Success) {
            sdk_store(0);
            return EOS_EResult_ToString(result);
        }
        sdk_store(2);
    } else if (previous != 2) {
        return "EOS SDK is initializing or shut down";
    }

    EOS_Platform_Options options = {0};
    options.ApiVersion = EOS_PLATFORM_OPTIONS_API_LATEST;
    options.ProductId = product;
    options.SandboxId = sandbox;
    options.DeploymentId = deployment;
    options.ClientCredentials.ClientId = client;
    options.ClientCredentials.ClientSecret = secret;
    options.Flags = EOS_PF_DISABLE_OVERLAY;
    EOS_HPlatform platform = EOS_Platform_Create(&options);
    if (platform == NULL) {
        return "EOS_Platform_Create returned no platform";
    }

    LobbyClient *session = calloc(1, sizeof(*session));
    if (session == NULL) {
        EOS_Platform_Release(platform);
        return "Could not allocate EOS session";
    }
    session->platform = platform;
    session->member_status = EOS_INVALID_NOTIFICATIONID;
    session->connection_request = EOS_INVALID_NOTIFICATIONID;
    session->connect = EOS_Platform_GetConnectInterface(platform);
    session->lobby = EOS_Platform_GetLobbyInterface(platform);
    session->p2p = EOS_Platform_GetP2PInterface(platform);
    if (session->connect == NULL || session->lobby == NULL || session->p2p == NULL) {
        vi_eos_stop(session);
        return "EOS Connect, Lobby or P2P interface unavailable";
    }
    EOS_Connect_CreateDeviceIdOptions device = {0};
    device.ApiVersion = EOS_CONNECT_CREATEDEVICEID_API_LATEST;
#if defined(_WIN32)
    device.DeviceModel = "Windows PC";
#elif defined(__APPLE__)
    device.DeviceModel = "Mac";
#else
    device.DeviceModel = "Linux PC";
#endif
    EOS_Connect_CreateDeviceId(session->connect, &device, session, device_created);
    const char *failure = wait_result(session);
    if (failure != NULL || !EOS_ProductUserId_IsValid(session->user)) {
        vi_eos_stop(session);
        return failure == NULL ? "EOS returned an invalid player identity" : failure;
    }
    EOS_Lobby_AddNotifyLobbyMemberStatusReceivedOptions notify = {0};
    notify.ApiVersion = EOS_LOBBY_ADDNOTIFYLOBBYMEMBERSTATUSRECEIVED_API_LATEST;
    session->member_status = EOS_Lobby_AddNotifyLobbyMemberStatusReceived(
        session->lobby, &notify, session, member_status_changed);
    if (session->member_status == EOS_INVALID_NOTIFICATIONID) {
        vi_eos_stop(session);
        return "EOS lobby member notifications unavailable";
    }
    *output = session;
    return NULL;
}

static void complete(LobbyClient *client, EOS_EResult result) {
    client->result = result;
    client->done = EOS_TRUE;
}

static EOS_EResult copy_lobby(LobbyClient *client, EOS_HLobbyDetails *details) {
    EOS_Lobby_CopyLobbyDetailsHandleOptions copy = {0};
    copy.ApiVersion = EOS_LOBBY_COPYLOBBYDETAILSHANDLE_API_LATEST;
    copy.LobbyId = client->lobby_id;
    copy.LocalUserId = client->user;
    return EOS_Lobby_CopyLobbyDetailsHandle(client->lobby, &copy, details);
}

static EOS_ProductUserId find_lobby_peer(LobbyClient *client, const char *target) {
    char local_id[EOS_PRODUCTUSERID_MAX_LENGTH + 1];
    if (!client->lobby_id[0] || write_id(client->user, local_id) != EOS_Success ||
        strcmp(target, local_id) == 0) return NULL;
    EOS_HLobbyDetails details = NULL;
    if (copy_lobby(client, &details) != EOS_Success) return NULL;
    EOS_LobbyDetails_GetMemberCountOptions count = {0};
    count.ApiVersion = EOS_LOBBYDETAILS_GETMEMBERCOUNT_API_LATEST;
    uint32_t members = EOS_LobbyDetails_GetMemberCount(details, &count);
    EOS_Bool found_local = EOS_FALSE;
    EOS_ProductUserId peer = NULL;
    for (uint32_t i = 0; i < members && i < 4; ++i) {
        EOS_LobbyDetails_GetMemberByIndexOptions entry = {0};
        entry.ApiVersion = EOS_LOBBYDETAILS_GETMEMBERBYINDEX_API_LATEST;
        entry.MemberIndex = i;
        EOS_ProductUserId id = EOS_LobbyDetails_GetMemberByIndex(details, &entry);
        char member_id[EOS_PRODUCTUSERID_MAX_LENGTH + 1];
        if (write_id(id, member_id) != EOS_Success) continue;
        if (strcmp(member_id, local_id) == 0) found_local = EOS_TRUE;
        if (strcmp(member_id, target) == 0) peer = id;
    }
    EOS_LobbyDetails_Release(details);
    return found_local ? peer : NULL;
}

static EOS_Bool is_lobby_peer(LobbyClient *client, EOS_ProductUserId peer) {
    char id[EOS_PRODUCTUSERID_MAX_LENGTH + 1];
    return write_id(peer, id) == EOS_Success && find_lobby_peer(client, id) != NULL;
}

static void EOS_CALL connection_requested(const EOS_P2P_OnIncomingConnectionRequestInfo *info) {
    LobbyClient *client = info->ClientData;
    if (info->SocketId == NULL || strcmp(info->SocketId->SocketName, client->socket.SocketName) != 0 ||
        !is_lobby_peer(client, info->RemoteUserId)) {
        return;
    }
    EOS_P2P_AcceptConnectionOptions accept = {0};
    accept.ApiVersion = EOS_P2P_ACCEPTCONNECTION_API_LATEST;
    accept.LocalUserId = client->user;
    accept.RemoteUserId = info->RemoteUserId;
    accept.SocketId = &client->socket;
    EOS_P2P_AcceptConnection(client->p2p, &accept);
}

static void open_lobby_socket(LobbyClient *client) {
    uint64_t hash = UINT64_C(14695981039346656037);
    for (const char *id = client->lobby_id; *id; ++id) {
        hash = (hash ^ (uint8_t)*id) * UINT64_C(1099511628211);
    }
    client->socket.ApiVersion = EOS_P2P_SOCKETID_API_LATEST;
    snprintf(client->socket.SocketName, sizeof(client->socket.SocketName), "vi1-%016llx",
              (unsigned long long)hash);
    EOS_P2P_AddNotifyPeerConnectionRequestOptions listen = {0};
    listen.ApiVersion = EOS_P2P_ADDNOTIFYPEERCONNECTIONREQUEST_API_LATEST;
    listen.LocalUserId = client->user;
    listen.SocketId = &client->socket;
    client->connection_request = EOS_P2P_AddNotifyPeerConnectionRequest(
        client->p2p, &listen, client, connection_requested);
}

static void close_lobby_socket(LobbyClient *client) {
    if (!client->socket.SocketName[0]) return;
    if (client->connection_request != EOS_INVALID_NOTIFICATIONID) {
        EOS_P2P_RemoveNotifyPeerConnectionRequest(client->p2p, client->connection_request);
        client->connection_request = EOS_INVALID_NOTIFICATIONID;
    }
    EOS_P2P_CloseConnectionsOptions close = {0};
    close.ApiVersion = EOS_P2P_CLOSECONNECTIONS_API_LATEST;
    close.LocalUserId = client->user;
    close.SocketId = &client->socket;
    EOS_P2P_CloseConnections(client->p2p, &close);
    client->socket.SocketName[0] = 0;
}

static void forget_lobby(LobbyClient *client) {
    close_lobby_socket(client);
    client->lobby_id[0] = 0;
}

static void EOS_CALL member_status_changed(const EOS_Lobby_LobbyMemberStatusReceivedCallbackInfo *info) {
    LobbyClient *client = info->ClientData;
    if (info->LobbyId == NULL || strcmp(client->lobby_id, info->LobbyId) != 0) return;
    switch (info->CurrentStatus) {
    case EOS_LMS_CLOSED:
        forget_lobby(client);
        return;
    case EOS_LMS_LEFT:
    case EOS_LMS_DISCONNECTED:
    case EOS_LMS_KICKED:
        break;
    default:
        return;
    }
    char local[EOS_PRODUCTUSERID_MAX_LENGTH + 1];
    char departed[EOS_PRODUCTUSERID_MAX_LENGTH + 1];
    if (write_id(client->user, local) != EOS_Success ||
        write_id(info->TargetUserId, departed) != EOS_Success) return;
    if (strcmp(departed, local) == 0) {
        // The SDK marks this event authoritative even while a copied lobby still lists us.
        forget_lobby(client);
    } else if (client->socket.SocketName[0]) {
        EOS_P2P_CloseConnectionOptions close = {0};
        close.ApiVersion = EOS_P2P_CLOSECONNECTION_API_LATEST;
        close.LocalUserId = client->user;
        close.RemoteUserId = info->TargetUserId;
        close.SocketId = &client->socket;
        EOS_P2P_CloseConnection(client->p2p, &close);
    }
}

static void entered(LobbyClient *client, EOS_EResult result, EOS_LobbyId id) {
    if (result == EOS_Success) {
        if (id == NULL || strlen(id) >= sizeof(client->lobby_id)) {
            result = EOS_UnexpectedError;
        } else {
            memcpy(client->lobby_id, id, strlen(id) + 1);
            open_lobby_socket(client);
        }
    }
    complete(client, result);
}

static void EOS_CALL created(const EOS_Lobby_CreateLobbyCallbackInfo *info) {
    entered(info->ClientData, info->ResultCode, info->LobbyId);
}

static void EOS_CALL joined(const EOS_Lobby_JoinLobbyCallbackInfo *info) {
    entered(info->ClientData, info->ResultCode, info->LobbyId);
}

static void EOS_CALL found(const EOS_LobbySearch_FindCallbackInfo *info) {
    complete(info->ClientData, info->ResultCode);
}

static void EOS_CALL kicked(const EOS_Lobby_KickMemberCallbackInfo *info) {
    complete(info->ClientData, info->ResultCode);
}

static void EOS_CALL updated(const EOS_Lobby_UpdateLobbyCallbackInfo *info) {
    complete(info->ClientData, info->ResultCode);
}

static void EOS_CALL left(const EOS_Lobby_LeaveLobbyCallbackInfo *info) {
    LobbyClient *client = info->ClientData;
    if (info->ResultCode == EOS_Success || info->ResultCode == EOS_NotFound) {
        forget_lobby(client);
        complete(client, EOS_Success);
    } else {
        complete(client, info->ResultCode);
    }
}

static const char *check_lobby(const LobbyClient *client, int32_t requires_lobby) {
    if (client->timed_out) {
        return "EOS platform session expired after a timeout";
    }
    if (!!client->lobby_id[0] != requires_lobby) {
        return requires_lobby ? "No active EOS lobby" : "Leave the current EOS lobby first";
    }
    return NULL;
}

const char *vi_eos_create(LobbyClient *client, const char *bucket) {
    const char *failure = check_lobby(client, VI_FALSE);
    if (failure != NULL) return failure;
    EOS_Lobby_CreateLobbyOptions options = {0};
    options.ApiVersion = EOS_LOBBY_CREATELOBBY_API_LATEST;
    options.LocalUserId = client->user;
    options.MaxLobbyMembers = 4;
    options.PermissionLevel = EOS_LPL_PUBLICADVERTISED;
    options.BucketId = bucket;
    // Keep the EOS lobby alive when its owner leaves; the Rust game session
    // separately decides whether canonical gameplay can continue.
    options.bDisableHostMigration = EOS_FALSE;
    options.bRejoinAfterKickRequiresInvite = EOS_TRUE;
    EOS_Lobby_CreateLobby(client->lobby, &options, client, created);
    return wait_result(client);
}

static const char *find_lobby(LobbyClient *client, const char *bucket,
                              const char *exact_id, EOS_HLobbyDetails *output) {
    *output = NULL;
    const char *failure = check_lobby(client, VI_FALSE);
    if (failure != NULL) return failure;
    EOS_Lobby_CreateLobbySearchOptions options = {0};
    options.ApiVersion = EOS_LOBBY_CREATELOBBYSEARCH_API_LATEST;
    options.MaxResults = 2;
    EOS_HLobbySearch search = NULL;
    EOS_EResult result = EOS_Lobby_CreateLobbySearch(client->lobby, &options, &search);
    if (result != EOS_Success) return EOS_EResult_ToString(result);

    if (exact_id != NULL) {
        EOS_LobbySearch_SetLobbyIdOptions id = {0};
        id.ApiVersion = EOS_LOBBYSEARCH_SETLOBBYID_API_LATEST;
        id.LobbyId = exact_id;
        result = EOS_LobbySearch_SetLobbyId(search, &id);
    } else {
        EOS_Lobby_AttributeData bucket_value = {0};
        bucket_value.ApiVersion = EOS_LOBBY_ATTRIBUTEDATA_API_LATEST;
        bucket_value.Key = EOS_LOBBY_SEARCH_BUCKET_ID;
        bucket_value.ValueType = EOS_AT_STRING;
        bucket_value.Value.AsUtf8 = bucket;
        EOS_LobbySearch_SetParameterOptions parameter = {0};
        parameter.ApiVersion = EOS_LOBBYSEARCH_SETPARAMETER_API_LATEST;
        parameter.Parameter = &bucket_value;
        parameter.ComparisonOp = EOS_CO_EQUAL;
        result = EOS_LobbySearch_SetParameter(search, &parameter);
    }

    if (result != EOS_Success) {
        failure = EOS_EResult_ToString(result);
    } else {
        EOS_LobbySearch_FindOptions find = {0};
        find.ApiVersion = EOS_LOBBYSEARCH_FIND_API_LATEST;
        find.LocalUserId = client->user;
        EOS_LobbySearch_Find(search, &find, client, found);
        failure = wait_result(client);
        // An exact-ID lookup with no result is not a network failure. Distinguish
        // it from a timeout so the UI can hide the ticket without losing it.
        if (exact_id != NULL && !client->timed_out && client->result == EOS_NotFound) {
            EOS_LobbySearch_Release(search);
            return NULL;
        }
    }

    EOS_HLobbyDetails details = NULL;
    if (failure == NULL) {
        EOS_LobbySearch_GetSearchResultCountOptions count = {0};
        count.ApiVersion = EOS_LOBBYSEARCH_GETSEARCHRESULTCOUNT_API_LATEST;
        switch (EOS_LobbySearch_GetSearchResultCount(search, &count)) {
        case 0:
            if (exact_id == NULL) failure = "No EOS lobby found for that code";
            break;
        case 1: {
            EOS_LobbySearch_CopySearchResultByIndexOptions entry = {0};
            entry.ApiVersion = EOS_LOBBYSEARCH_COPYSEARCHRESULTBYINDEX_API_LATEST;
            result = EOS_LobbySearch_CopySearchResultByIndex(search, &entry, &details);
            if (result != EOS_Success) failure = EOS_EResult_ToString(result);
            break;
        }
        default:
            failure = "More than one EOS lobby matches that code";
        }
    }
    EOS_LobbySearch_Release(search);
    if (failure != NULL) {
        if (details != NULL) EOS_LobbyDetails_Release(details);
        return failure;
    }
    *output = details;
    return NULL;
}

static const char *join_details(LobbyClient *client, EOS_HLobbyDetails details) {
    EOS_Lobby_JoinLobbyOptions join = {0};
    join.ApiVersion = EOS_LOBBY_JOINLOBBY_API_LATEST;
    join.LocalUserId = client->user;
    join.LobbyDetailsHandle = details;
    EOS_Lobby_JoinLobby(client->lobby, &join, client, joined);
    const char *failure = wait_result(client);
    return failure;
}

const char *vi_eos_join(LobbyClient *client, const char *bucket) {
    EOS_HLobbyDetails details = NULL;
    const char *failure = find_lobby(client, bucket, NULL, &details);
    if (failure != NULL) return failure;
    if (details == NULL) return "No EOS lobby found for that code";
    failure = join_details(client, details);
    EOS_LobbyDetails_Release(details);
    return failure;
}

// The opaque EOS lobby ID is copied immediately by the owning Rust worker.
const char *vi_eos_current_lobby_id(const LobbyClient *client) {
    return client->lobby_id[0] ? client->lobby_id : NULL;
}

// Probe, or revalidate and join from the same exact search handle. Never join
// the lobby solely from its human-friendly six-character code.
const char *vi_eos_reconnect(LobbyClient *client, const char *bucket,
    const char *exact_id, const char *expected_owner, int32_t join, int32_t *active) {
    *active = VI_FALSE;
    // Owner identity can change after EOS host migration. The exact immutable
    // lobby ID and bucket still prevent joining a different lobby with the same code.
    (void)expected_owner;
    EOS_HLobbyDetails details = NULL;
    const char *failure = find_lobby(client, bucket, exact_id, &details);
    if (failure != NULL || details == NULL) return failure;
    EOS_LobbyDetails_CopyInfoOptions copy = {0};
    copy.ApiVersion = EOS_LOBBYDETAILS_COPYINFO_API_LATEST;
    EOS_LobbyDetails_Info *info = NULL;
    EOS_EResult result = EOS_LobbyDetails_CopyInfo(details, &copy, &info);
    if (result == EOS_Success && info != NULL) {
        char owner[EOS_PRODUCTUSERID_MAX_LENGTH + 1] = {0};
        result = write_id(info->LobbyOwnerUserId, owner);
        if (result == EOS_Success && info->LobbyId != NULL && info->BucketId != NULL &&
            strcmp(info->LobbyId, exact_id) == 0 && strcmp(info->BucketId, bucket) == 0 &&
            owner[0] != '\0') {
            *active = VI_TRUE;
            if (join) failure = join_details(client, details);
        }
        EOS_LobbyDetails_Info_Release(info);
    }
    if (result != EOS_Success) failure = EOS_EResult_ToString(result);
    EOS_LobbyDetails_Release(details);
    return failure;
}

const char *vi_eos_kick(LobbyClient *client, const char *target) {
    const char *failure = check_lobby(client, VI_TRUE);
    if (failure != NULL) return failure;
    EOS_ProductUserId target_user = find_lobby_peer(client, target);
    if (target_user == NULL) {
        return "Invalid EOS member to kick";
    }
    EOS_Lobby_KickMemberOptions options = {0};
    options.ApiVersion = EOS_LOBBY_KICKMEMBER_API_LATEST;
    options.LobbyId = client->lobby_id;
    options.LocalUserId = client->user;
    options.TargetUserId = target_user;
    EOS_Lobby_KickMember(client->lobby, &options, client, kicked);
    return wait_result(client);
}

const char *vi_eos_leave(LobbyClient *client) {
    // Cleanup is idempotent when a lobby already closed or the client was removed.
    if (!client->timed_out && !client->lobby_id[0]) return NULL;
    const char *failure = check_lobby(client, VI_TRUE);
    if (failure != NULL) return failure;
    EOS_Lobby_LeaveLobbyOptions options = {0};
    options.ApiVersion = EOS_LOBBY_LEAVELOBBY_API_LATEST;
    options.LobbyId = client->lobby_id;
    options.LocalUserId = client->user;
    EOS_Lobby_LeaveLobby(client->lobby, &options, client, left);
    return wait_result(client);
}

typedef struct {
    char local_id[33];
    char owner_id[33];
    char members[4][33];
    uint32_t count;
    char save_name[65];
    char revision[17];
    uint8_t ready[4];
    char member_names[4][97];
    uint8_t shaders[4];
    uint8_t running;
} LobbySnapshot;

static const char save_key[] = "vi_save_name";
static const char revision_key[] = "vi_save_revision";
static const char ready_key[] = "vi_ready_revision";
static const char name_key[] = "vi_player_name";
static const char shaders_key[] = "vi_player_shaders";
static const char running_key[] = "vi_game_running";

static void read_attribute(EOS_Lobby_Attribute *attribute, char *out, size_t capacity) {
    if (capacity > 0 && attribute != NULL && attribute->Data != NULL &&
        attribute->Data->ValueType == EOS_AT_STRING && attribute->Data->Value.AsUtf8 != NULL) {
        const char *value = attribute->Data->Value.AsUtf8;
        size_t length = strlen(value);
        if (length >= capacity) length = capacity - 1;
        memcpy(out, value, length);
        out[length] = '\0';
    }
}

static void read_lobby_attribute(EOS_HLobbyDetails details, const char *key,
                                 char *out, size_t capacity) {
    EOS_LobbyDetails_CopyAttributeByKeyOptions options = {0};
    options.ApiVersion = EOS_LOBBYDETAILS_COPYATTRIBUTEBYKEY_API_LATEST;
    options.AttrKey = key;
    EOS_Lobby_Attribute *attribute = NULL;
    if (EOS_LobbyDetails_CopyAttributeByKey(details, &options, &attribute) == EOS_Success) {
        read_attribute(attribute, out, capacity);
        EOS_Lobby_Attribute_Release(attribute);
    }
}

static void read_member_attribute(EOS_HLobbyDetails details, EOS_ProductUserId id,
                                  const char *key, char *out, size_t capacity) {
    EOS_LobbyDetails_CopyMemberAttributeByKeyOptions options = {0};
    options.ApiVersion = EOS_LOBBYDETAILS_COPYMEMBERATTRIBUTEBYKEY_API_LATEST;
    options.TargetUserId = id;
    options.AttrKey = key;
    EOS_Lobby_Attribute *attribute = NULL;
    if (EOS_LobbyDetails_CopyMemberAttributeByKey(details, &options, &attribute) == EOS_Success) {
        read_attribute(attribute, out, capacity);
        EOS_Lobby_Attribute_Release(attribute);
    }
}

static EOS_Bool member_ready(EOS_HLobbyDetails details, EOS_ProductUserId id, const char *revision) {
    if (!revision[0]) return EOS_FALSE;
    char value[17] = {0};
    read_member_attribute(details, id, ready_key, value, sizeof(value));
    return strcmp(revision, value) == 0;
}

static EOS_EResult set_attribute(EOS_HLobbyModification modification, const char *key,
                                const char *value, int32_t member) {
    EOS_Lobby_AttributeData attribute = {0};
    attribute.ApiVersion = EOS_LOBBY_ATTRIBUTEDATA_API_LATEST;
    attribute.Key = key;
    attribute.ValueType = EOS_AT_STRING;
    attribute.Value.AsUtf8 = value;
    if (member) {
        EOS_LobbyModification_AddMemberAttributeOptions options = {0};
        options.ApiVersion = EOS_LOBBYMODIFICATION_ADDMEMBERATTRIBUTE_API_LATEST;
        options.Attribute = &attribute;
        options.Visibility = EOS_LAT_PUBLIC;
        return EOS_LobbyModification_AddMemberAttribute(modification, &options);
    }
    EOS_LobbyModification_AddAttributeOptions options = {0};
    options.ApiVersion = EOS_LOBBYMODIFICATION_ADDATTRIBUTE_API_LATEST;
    options.Attribute = &attribute;
    options.Visibility = EOS_LAT_PUBLIC;
    return EOS_LobbyModification_AddAttribute(modification, &options);
}

static const char *update_attributes(LobbyClient *client, const char *save_name,
                                     const char *revision, const char *member_key, const char *lobby_key) {
    int32_t member = member_key != NULL;
    const char *failure = check_lobby(client, VI_TRUE);
    if (failure != NULL) return failure;
    EOS_Lobby_UpdateLobbyModificationOptions begin = {0};
    begin.ApiVersion = EOS_LOBBY_UPDATELOBBYMODIFICATION_API_LATEST;
    begin.LocalUserId = client->user;
    begin.LobbyId = client->lobby_id;
    EOS_HLobbyModification modification = NULL;
    EOS_EResult result = EOS_Lobby_UpdateLobbyModification(client->lobby, &begin, &modification);
    if (result != EOS_Success) return EOS_EResult_ToString(result);
    result = set_attribute(modification, member ? member_key : (lobby_key != NULL ? lobby_key : revision_key), revision, member);
    if (result == EOS_Success && !member && lobby_key == NULL) {
        result = set_attribute(modification, save_key, save_name, VI_FALSE);
    }
    if (result == EOS_Success) {
        EOS_Lobby_UpdateLobbyOptions options = {0};
        options.ApiVersion = EOS_LOBBY_UPDATELOBBY_API_LATEST;
        options.LobbyModificationHandle = modification;
        EOS_Lobby_UpdateLobby(client->lobby, &options, client, updated);
        failure = wait_result(client);
    } else {
        failure = EOS_EResult_ToString(result);
    }
    EOS_LobbyModification_Release(modification);
    return failure;
}

static EOS_EResult write_id(EOS_ProductUserId id, char *output) {
    int32_t size = EOS_PRODUCTUSERID_MAX_LENGTH + 1;
    return EOS_ProductUserId_ToString(id, output, &size);
}

const char *vi_eos_snapshot(LobbyClient *client, LobbySnapshot *snapshot) {
    if (client->timed_out) return "EOS platform session expired after a timeout";
    EOS_Platform_Tick(client->platform);
    if (!client->lobby_id[0]) return NULL;

    EOS_HLobbyDetails details = NULL;
    EOS_EResult result = copy_lobby(client, &details);
    if (result == EOS_NotFound) {
        forget_lobby(client);
        return NULL;
    }
    if (result != EOS_Success) return EOS_EResult_ToString(result);

    read_lobby_attribute(details, save_key, snapshot->save_name, sizeof(snapshot->save_name));
    read_lobby_attribute(details, revision_key, snapshot->revision, sizeof(snapshot->revision));
    char running[8] = {0};
    read_lobby_attribute(details, running_key, running, sizeof(running));
    snapshot->running = (uint8_t)(strcmp(running, "1") == 0);
    EOS_LobbyDetails_GetMemberCountOptions count = {0};
    count.ApiVersion = EOS_LOBBYDETAILS_GETMEMBERCOUNT_API_LATEST;
    uint32_t members = EOS_LobbyDetails_GetMemberCount(details, &count);
    EOS_LobbyDetails_GetLobbyOwnerOptions owner = {0};
    owner.ApiVersion = EOS_LOBBYDETAILS_GETLOBBYOWNER_API_LATEST;
    result = write_id(client->user, snapshot->local_id);
    if (result == EOS_Success) {
        result = write_id(EOS_LobbyDetails_GetLobbyOwner(details, &owner), snapshot->owner_id);
    }
    EOS_Bool local_found = EOS_FALSE;
    if (members > 4) result = EOS_UnexpectedError;
    for (uint32_t i = 0; result == EOS_Success && i < members; ++i) {
        EOS_LobbyDetails_GetMemberByIndexOptions member = {0};
        member.ApiVersion = EOS_LOBBYDETAILS_GETMEMBERBYINDEX_API_LATEST;
        member.MemberIndex = i;
        EOS_ProductUserId id = EOS_LobbyDetails_GetMemberByIndex(details, &member);
        result = write_id(id, snapshot->members[i]);
        snapshot->ready[i] = (uint8_t)member_ready(details, id, snapshot->revision);
        read_member_attribute(details, id, name_key, snapshot->member_names[i], sizeof(snapshot->member_names[i]));
        char shaders[8] = {0};
        read_member_attribute(details, id, shaders_key, shaders, sizeof(shaders));
        if (strcmp(shaders, "1") == 0) snapshot->shaders[i] = 1;
        if (strcmp(shaders, "2") == 0) snapshot->shaders[i] = 2;
        if (strcmp(shaders, "3") == 0) snapshot->shaders[i] = 3;
        if (result == EOS_Success && strcmp(snapshot->members[i], snapshot->local_id) == 0) {
            local_found = EOS_TRUE;
        }
    }
    EOS_LobbyDetails_Release(details);
    if (result != EOS_Success) return EOS_EResult_ToString(result);
    if (local_found) {
        snapshot->count = members;
    } else {
        forget_lobby(client);
    }
    return NULL;
}

const char *vi_eos_select_save(LobbyClient *client, const char *name, const char *revision) {
    return update_attributes(client, name, revision, NULL, NULL);
}

const char *vi_eos_set_running(LobbyClient *client, int32_t running) {
    return update_attributes(client, NULL, running ? "1" : "0", NULL, running_key);
}

const char *vi_eos_set_shaders(LobbyClient *client, uint8_t shaders) {
    static const char *const values[] = {"0", "1", "2", "3"};
    if (shaders >= sizeof(values) / sizeof(values[0])) return "Invalid shader status";
    return update_attributes(client, NULL, values[shaders], shaders_key, NULL);
}

const char *vi_eos_ready(LobbyClient *client, int32_t ready) {
    LobbySnapshot snapshot = {0};
    if (!ready) return update_attributes(client, NULL, "-", ready_key, NULL);
    const char *failure = vi_eos_snapshot(client, &snapshot);
    if (failure != NULL) return failure;
    if (!snapshot.count || !snapshot.revision[0]) return "Lobby world is not initialized yet";
    return update_attributes(client, NULL, snapshot.revision, ready_key, NULL);
}

const char *vi_eos_set_name(LobbyClient *client, const char *name) {
    if (!name || !name[0] || strlen(name) > 96) return "Invalid player name";
    return update_attributes(client, NULL, name, name_key, NULL);
}

static const char *send_packet(LobbyClient *client, const char *target, const uint8_t *data, uint32_t len, uint8_t channel) {
    const char *failure = check_lobby(client, VI_TRUE);
    if (failure != NULL) return failure;
    if (client->connection_request == EOS_INVALID_NOTIFICATIONID) return "EOS P2P is unavailable";
    if (!len || len > EOS_P2P_MAX_PACKET_SIZE) return "Invalid EOS packet length";
    EOS_ProductUserId peer = find_lobby_peer(client, target);
    if (peer == NULL) return "EOS peer is not in the active lobby";

    EOS_P2P_SendPacketOptions options = {0};
    options.ApiVersion = EOS_P2P_SENDPACKET_API_LATEST;
    options.LocalUserId = client->user;
    options.RemoteUserId = peer;
    options.SocketId = &client->socket;
    options.Channel = channel;
    options.Data = data;
    options.DataLengthBytes = len;
    // Text is reliable on its own channel; voice and pose packets expire quickly.
    const int reliable = channel == gameplay_channel || channel == chat_channel;
    options.bAllowDelayedDelivery = reliable ? EOS_TRUE : EOS_FALSE;
    options.Reliability = reliable ? EOS_PR_ReliableOrdered : EOS_PR_UnreliableUnordered;
    EOS_EResult result = EOS_P2P_SendPacket(client->p2p, &options);
    return result == EOS_Success ? NULL : EOS_EResult_ToString(result);
}

const char *vi_eos_send(LobbyClient *client, const char *target, const uint8_t *data, uint32_t len) {
    return send_packet(client, target, data, len, gameplay_channel);
}

const char *vi_eos_send_visual(LobbyClient *client, const char *target, const uint8_t *data, uint32_t len) {
    return send_packet(client, target, data, len, visual_channel);
}

const char *vi_eos_send_voice(LobbyClient *client, const char *target, const uint8_t *data, uint32_t len) {
    return send_packet(client, target, data, len, voice_channel);
}

const char *vi_eos_send_chat(LobbyClient *client, const char *target, const uint8_t *data, uint32_t len) {
    return send_packet(client, target, data, len, chat_channel);
}

static const char *receive_packet(LobbyClient *client, char *peer_id, uint8_t *data, uint32_t *len,
                                  const uint8_t *requested_channel) {
    *len = 0;
    if (client->timed_out) return "EOS platform session expired after a timeout";
    EOS_Platform_Tick(client->platform);
    if (!client->lobby_id[0]) return NULL;
    if (client->connection_request == EOS_INVALID_NOTIFICATIONID) return "EOS P2P is unavailable";
    EOS_P2P_ReceivePacketOptions options = {0};
    options.ApiVersion = EOS_P2P_RECEIVEPACKET_API_LATEST;
    options.LocalUserId = client->user;
    options.MaxDataSizeBytes = EOS_P2P_MAX_PACKET_SIZE;
    options.RequestedChannel = requested_channel;
    // Discard packets for other sockets and departed peers with bounded work per call.
    for (int i = 0; i < 8; ++i) {
        EOS_ProductUserId peer = NULL;
        EOS_P2P_SocketId socket = {0};
        socket.ApiVersion = EOS_P2P_SOCKETID_API_LATEST;
        uint8_t channel = 0;
        uint32_t size = 0;
        EOS_EResult result = EOS_P2P_ReceivePacket(client->p2p, &options, &peer, &socket,
                                                 &channel, data, &size);
        if (result == EOS_NotFound) return NULL;
        if (result != EOS_Success) return EOS_EResult_ToString(result);
        if (channel != *requested_channel || strcmp(socket.SocketName, client->socket.SocketName) != 0 ||
            !is_lobby_peer(client, peer)) {
            continue;
        }
        result = write_id(peer, peer_id);
        if (result != EOS_Success) return EOS_EResult_ToString(result);
        *len = size;
        return NULL;
    }
    return NULL;
}

const char *vi_eos_receive(LobbyClient *client, char *peer_id, uint8_t *data, uint32_t *len) {
    return receive_packet(client, peer_id, data, len, &gameplay_channel);
}

const char *vi_eos_receive_visual(LobbyClient *client, char *peer_id, uint8_t *data, uint32_t *len) {
    return receive_packet(client, peer_id, data, len, &visual_channel);
}

const char *vi_eos_receive_voice(LobbyClient *client, char *peer_id, uint8_t *data, uint32_t *len) {
    return receive_packet(client, peer_id, data, len, &voice_channel);
}

const char *vi_eos_receive_chat(LobbyClient *client, char *peer_id, uint8_t *data, uint32_t *len) {
    return receive_packet(client, peer_id, data, len, &chat_channel);
}
